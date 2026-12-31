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
import hashlib
import html
import json
import math
import posixpath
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
             "make -C plane plane && CATORY_THREADS=1 BLOOD_THREADS=1 "
             "python3 -I -B plane/validation/bending.py --ny 8 16 32 64 128 256 "
             "--repeat 3 --json plane/validation/results.new.json"),
    "thermo": ("plane/validation/thermoelastic/results.json",
               "make -C plane plane && make -C thermal thermal && "
               "python3 -I -B plane/validation/thermoelastic/measure.py "
               "--json plane/validation/thermoelastic/results.new.json"),
    "bilayer": ("plane/validation/bilayer/results.json",
                "make -C plane plane && make -C thermal thermal && "
                "python3 -I -B plane/validation/bilayer/measure.py "
                "--json plane/validation/bilayer/results.new.json"),
    "bilayer_note": ("plane/validation/bilayer/README.md",
                     "make -C plane plane && make -C thermal thermal && "
                     "python3 -m unittest discover -s plane/validation/bilayer -v"),
    "dynamic": ("dynamics/validation/results.json",
                "make -C dynamics dynamics && python3 -I dynamics/validation/measure.py "
                "--json dynamics/validation/results.new.json"),
    "contact": ("contact/validation/results.json",
                "make -C contact contact && "
                "python3 -I contact/validation/measure.py --json contact/validation/results.new.json && "
                "python3 -I -m unittest discover -s contact/validation"),
    "contact_note": ("contact/validation/README.md",
                     "python3 -I -m unittest discover -s contact/validation"),
    "scenarios": ("python/SCENARIOS.md",
                  "make -C plastic plastic && make -C contact contact && "
                  "make -C dynamics dynamics && PYTHONPATH=python "
                  "python3 python/examples/preload_branches.py butee.vtu"),
    "external": ("python/studies/notched_beam/external/README.md",
                 "python3 -I -m unittest discover -s python/studies/notched_beam/external "
                 "-p \"test_*.py\" -v"),
    "study": ("python/studies/notched_beam/README.md",
              "PYTHONPATH=python python3 python/studies/notched_beam/peak_fit.py "
              "zenodo.24785838.zip --timeout 1800 > fit.json"),
    "refine": ("python/studies/notched_beam/refinement/results.json",
               "python3 -I python/studies/notched_beam/refinement/step_refinement.py summarize "
               "--case baseline=WORK/baseline.json --case refined-0.01=WORK/refined-0.01.json "
               "--output python/studies/notched_beam/refinement/results.new.json"),
    "finite": ("finite_strain/validation/results.json",
               "make -C finite_strain finite_strain && "
               "python3 -I finite_strain/validation/work.py "
               "--json finite_strain/validation/results.new.json && "
               "python3 -I -m unittest discover -s finite_strain/validation"),
    "finite_note": ("finite_strain/validation/README.md",
                    "python3 -I -m unittest discover -s finite_strain/validation"),
    "cohesive": ("benchmarks/cohesive/results.json",
                 "make -C damage check test && python3 -I benchmarks/cohesive/measure.py "
                 "--json /tmp/cohesive.json && python3 -I -m unittest discover -s benchmarks/cohesive"),
    "cohesive_ref": ("benchmarks/cohesive/README.md",
                     "python3 -I -m unittest discover -s benchmarks/cohesive -p test_reference.py"),
    "damage_note": ("damage/README.md", "make -C damage check test"),
    "plastic": ("plastic/validation/results.json",
                "make -C plastic plastic && "
                "python3 -I plastic/validation/measure.py --json plastic/validation/results.new.json"),
    "chain": ("plastic/chain_validation/results.json",
              "make -C plastic plastic && python3 -I plastic/chain_validation/measure.py "
              "--json plastic/chain_validation/results.new.json"),
    "cmp": ("comparisons/results.json",
            "/usr/bin/python3 -B comparisons/run.py --repeat 5 --json comparisons/results.new.json"),
    "c3m": ("comparisons/cast3m_results.json",
            "CAST3M=/path/to/launcher /usr/bin/python3 -B comparisons/cast3m.py run && "
            "/usr/bin/python3 -B comparisons/cast3m.py verify "
            "# compare Catory aux sorties Cast3M sans écrire comparisons/cast3m_results.json"),
    "s3d": ("solid/validation/scale3d/results/ladder-797eff4.json",
            "make -C solid solid && python3 -I solid/validation/scale3d/bench.py --cells 8 16 24 32 48 69 "
            "--threads 8 --compare 48 69 --out OUT.json"),
    "s3dh": ("solid/validation/scale3d/results/ladder.json",
             "archive historique de la première campagne 3D (antérieure à 3faf77e), non rejouée"),
    "m2d": ("perf/pcg/results/ny512.json",
            "python3 -I perf/pcg/bench.py --ny 512 --threads 1 8 --rounds 1 --witness $W --out new-ny512.json"),
    "m2dv": ("perf/pcg/results/bending-ny512-t8.json",
             "CATORY_THREADS=8 python3 -I plane/validation/bending.py --ny 256 512 --repeat 1 --json new-bending.json"),
    "m2di": ("perf/pcg/results/bending-integrated-ny512-t4.json",
             "make -C plane plane && CATORY_THREADS=4 BLOOD_THREADS=4 nice -n 10 "
             "python3 -I -B plane/validation/bending.py --ny 256 512 --repeat 1 "
             "--json perf/pcg/results/bending-integrated-ny512-t4.new.json"),
    "m2di_pre_ranking": ("perf/pcg/results/history/bending-integrated-ny512-t4-ab2ec602.json",
                 "archive du rapport antérieur au classement mécanique des corrections, non rejoué"),
    "bend_pre_ranking": ("plane/validation/history/results-ab2ec602.json",
                 "archive du rapport antérieur au classement mécanique des corrections, non rejoué"),
    "le1_pre_ranking": ("plane/validation/history/le1-replay-ab2ec602.json",
                "archive du rapport antérieur au classement mécanique des corrections, non rejoué"),
    "bilayer_pre_ranking": ("plane/validation/history/bilayer-a99c8db6.json",
                    "archive du rapport antérieur au classement mécanique des corrections, non rejoué"),
    "thermo_pre_ranking": ("plane/validation/history/thermoelastic-a99c8db6.json",
                   "archive du rapport antérieur au classement mécanique des corrections, non rejoué"),
    "m2di_pre_triples": ("perf/pcg/results/history/bending-integrated-ny512-t4-6a928591.json",
                 "archive du rapport antérieur à la recherche par triplets, non rejoué"),
    "bend_pre_triples": ("plane/validation/history/results-6a928591.json",
                 "archive du rapport antérieur à la recherche par triplets, non rejoué"),
    "le1_pre_triples": ("plane/validation/history/le1-replay-6a928591.json",
                "archive du rapport antérieur à la recherche par triplets, non rejoué"),
    "bilayer_pre_triples": ("plane/validation/history/bilayer-6189aa90.json",
                    "archive du rapport antérieur à la recherche par triplets, non rejoué"),
    "thermo_pre_triples": ("plane/validation/history/thermoelastic-6189aa90.json",
                   "archive du rapport antérieur à la recherche par triplets, non rejoué"),
    "m2di_pre_spectral": ("perf/pcg/results/history/bending-integrated-ny512-t4-4be46a69.json",
                 "archive du rapport antérieur à la correction mécanique spectrale, non rejoué"),
    "bend_pre_spectral": ("plane/validation/history/results-4be46a69.json",
                 "archive du rapport antérieur à la correction mécanique spectrale, non rejoué"),
    "le1_pre_spectral": ("plane/validation/history/le1-replay-4be46a69.json",
                "archive du rapport antérieur à la correction mécanique spectrale, non rejoué"),
    "bilayer_pre_spectral": ("plane/validation/history/bilayer-e41aadc5.json",
                    "archive du rapport antérieur à la correction mécanique spectrale, non rejoué"),
    "thermo_pre_spectral": ("plane/validation/history/thermoelastic-e41aadc5.json",
                   "archive du rapport antérieur à la correction mécanique spectrale, non rejoué"),
    "m2di_old": ("perf/pcg/results/history/bending-integrated-ny512-t4-12a6dd34.json",
                 "archive du rapport antérieur au correctif J2, non rejoué"),
    "bend_old": ("plane/validation/history/results-12a6dd34.json",
                 "archive du rapport antérieur au correctif J2, non rejoué"),
    "le1_old": ("plane/validation/history/le1-replay-12a6dd34.json",
                "archive du rapport antérieur au correctif J2, non rejoué"),
    "bilayer_old": ("plane/validation/history/bilayer-d3306bb5.json",
                    "archive du rapport antérieur au correctif J2, non rejoué"),
    "thermo_old": ("plane/validation/history/thermoelastic-d3306bb5.json",
                   "archive du rapport antérieur au correctif J2, non rejoué"),
    "spatial": ("python/studies/notched_beam/mesh_refinement/results.json",
                "PYTHONPATH=python python3 -I python/studies/notched_beam/mesh_refinement/"
                "mesh_refinement.py summarize --case baseline=WORK/baseline.json "
                "--case h-0.020=WORK/h-0.020.json --case h-0.015=WORK/h-0.015.json "
                "--case h-0.0125=WORK/h-0.0125.json "
                "--output python/studies/notched_beam/mesh_refinement/results.new.json"),
    "spatial_note": ("python/studies/notched_beam/mesh_refinement/README.md",
                     "PYTHONPATH=python python3 -m unittest discover -s "
                     "python/studies/notched_beam/mesh_refinement -p \"test_*.py\" -v"),
    "spatial_h8": ("python/studies/notched_beam/mesh_refinement/h8_direct.json",
                   "essai direct séparé depuis zéro hors dépôt, non rejoué ; voir "
                   "python/studies/notched_beam/mesh_refinement/README.md"),
    "uncertainty": ("python/studies/notched_beam/uncertainty/results.json",
                    "study=python/studies/notched_beam; python3 -I \"$study/uncertainty/confrontation.py\" "
                    "--archive \"$ARCHIVE\" --reference \"$EP134_REFERENCE\" --fit \"$FIT_REPORT\" "
                    "--calibration-case \"$EP134_CASE\" --case Ep235-h10-direct=\"$EP235_CASE\" "
                    "--case Ep121-h10-direct=\"$EP121_DIRECT\" --case Ep121-h10-pcg=\"$EP121_PCG\" "
                    "--case Ep121-h20-direct=\"$EP121_H20\" --case Ep121-h15-direct=\"$EP121_H15\" "
                    "--case Ep121-h12p5-direct=\"$EP121_H125\" "
                    "--case Ep121-h8-direct=\"$study/mesh_refinement/h8_direct.json\" "
                    "--case Ep121-h10-refined28-direct=\"$EP121_REFINED28\" "
                    "--provenance \"$study/uncertainty/provenance.json\" "
                    "--output \"$study/uncertainty/results.new.json\""),
    "uncertainty_note": ("python/studies/notched_beam/uncertainty/README.md",
                         "python3 -I -m unittest discover -s python/studies/notched_beam/uncertainty "
                         "-p \"test_*.py\" -v"),
    "uncertainty_provenance": ("python/studies/notched_beam/uncertainty/provenance.json",
                               "manifeste portable : rôles logiques et empreintes SHA-256 ; "
                               "voir python/studies/notched_beam/uncertainty/README.md"),
    "uncertainty_replay_note": ("python/studies/notched_beam/uncertainty/replay/README.md",
                                "python3 -I -B -m unittest discover -s "
                                "python/studies/notched_beam/uncertainty/replay -p \"test_*.py\" -v"),
    "uncertainty_replay": ("python/studies/notched_beam/uncertainty/replay/replay.py",
                           "python3 -I python/studies/notched_beam/uncertainty/replay/replay.py "
                           "--archive /path/to/zenodo.24785838.zip"),
    "uncertainty_replay_minimal": (
        "python/studies/notched_beam/uncertainty/replay/minimal_histories.json",
        "extrait minimal versionné ; voir python/studies/notched_beam/uncertainty/replay/README.md"),
    "h8_bisect1": ("python/studies/notched_beam/h8_refinement/bisect1_proof.json",
                   "preuve compacte agrégée hors ligne ; sorties brutes absentes de l’archive publique, non rejouée"),
    "h8_bisect2": ("python/studies/notched_beam/h8_refinement/bisect2_proof.json",
                   "preuve compacte agrégée hors ligne ; sorties brutes absentes de l’archive publique, non rejouée"),
    "h8_bisect3": ("python/studies/notched_beam/h8_refinement/bisect3_refusal.json",
                   "refus compact hors ligne ; aucune sortie exploitable, non rejoué"),
    "h8_refinement_readme": ("python/studies/notched_beam/h8_refinement/README.md",
                             "notice du lot ; preuves compactes non rejouées"),
    "h8_bisect2_note": ("python/studies/notched_beam/h8_refinement/BISECT2_NOTICE.md",
                        "notice publique du lot ; preuve compacte non rejouée"),
    "h8_bisect3_note": ("python/studies/notched_beam/h8_refinement/BISECT3_REFUSAL_NOTICE.md",
                        "avis public de refus unique ; aucune relance autorisée"),
    "tie2d_proof": ("reinforced/validation/tie2d_nonaffine/PROOF.json",
                    "preuve compacte agrégée hors ligne ; entrées brutes absentes de l’archive publique, non rejouée"),
    "tie2d_results": ("reinforced/validation/tie2d_nonaffine/RESULTATS.md",
                      "notice de résultats hors ligne ; rapport complet non publié"),
    "tie2d_readme": ("reinforced/validation/tie2d_nonaffine/README.md",
                     "notice du pilote hors ligne ; sans exécution du solveur"),
    "wu_public_source": ("article/wu_elastic_source.json",
                         "saisie bibliographique publique depuis Wu (2010), "
                         "DOI 10.26190/unsworks/23066 ; aucune donnée tierce reproduite"),
    "exploratory_aggregates": ("article/exploratory_aggregates.json",
                               "agrégats dérivés originaux rédigés hors ligne ; "
                               "aucun rejeu public de données absentes"),
    "exploratory_notice": ("article/exploratory_notice.md",
                           "notice rédigée hors ligne ; aucun solveur, aucun rejeu public"),
    "ny384": ("perf/phase5/scale/results/ny384-trial-traced.json",
              "compilations préalables : voir perf/phase5/scale/README.md ; "
              "python3 -I perf/phase5/scale/bench_scale.py --ny 384 --repeat 1 "
              "--out perf/phase5/scale/results/ny384-trial-traced-replay.json"),
    "ny512": ("perf/phase5/scale/results/ny512-trial-traced.json",
              "compilations préalables : voir perf/phase5/scale/README.md ; "
              "python3 -I perf/phase5/scale/bench_scale.py --ny 512 --repeat 1 "
              "--out perf/phase5/scale/results/ny512-trial-traced-replay.json"),
    "ny768": ("perf/phase5/scale/results/ny768-trial-traced.json",
              "compilations préalables : voir perf/phase5/scale/README.md ; "
              "python3 -I perf/phase5/scale/bench_scale.py --ny 768 --repeat 1 "
              "--out perf/phase5/scale/results/ny768-trial-traced-replay.json"),
    "ny1024": ("perf/phase5/scale/results/ny1024-trial-traced.json",
               "compilations préalables : voir perf/phase5/scale/README.md ; "
               "essai unique sous copie isolée de l'archive feb14e1, non rejoué"),
    "pause": ("perf/phase5/scale/results/ny1024-pause.json",
              "cd perf/phase5/scale && python3 -I pause_gate.py --candidate "
              "results/ny1024-trial-traced.json --baseline results/ny768-trial-traced.json "
              "--out NEW.json # code 1 attendu ; comparer à results/ny1024-pause.json"),
    "pause_gate": ("perf/phase5/scale/pause_gate.py",
                   "python3 -m unittest discover -s perf/phase5/scale -v"),
    "scale_note": ("perf/phase5/scale/README.md",
                   "python3 -m unittest discover -s perf/phase5/scale -v"),
    "par128": ("perf/phase5/parallel/results/ny128-parallel-traced.json",
               "compilations préalables : voir perf/phase5/parallel/README.md ; "
               "python3 -I perf/phase5/parallel/bench_parallel.py --ny 128 --repeat 3 "
               "--out perf/phase5/parallel/results/ny128-parallel-traced-replay.json"),
    "par256": ("perf/phase5/parallel/results/ny256-parallel-traced.json",
               "compilations préalables : voir perf/phase5/parallel/README.md ; "
               "python3 -I perf/phase5/parallel/bench_parallel.py --ny 256 --repeat 1 "
               "--threads 1 2 4 8 16 --out "
               "perf/phase5/parallel/results/ny256-parallel-traced-replay.json"),
    "par512": ("perf/phase5/parallel/results/ny512-parallel-traced.json",
               "rapport partiel archivé, sans relance"),
    "par_note": ("perf/phase5/parallel/README.md",
                 "python3 -m unittest discover -s perf/phase5/parallel -v"),
    "reinforced_note": ("reinforced/README.md", "make -C reinforced check lint test verify-tie2d"),
    "t256": ("perf/pcg/results/ny256.json",
             "python3 -I perf/pcg/bench.py --ny 256 --rounds 3 --witness $W --out new-ny256.json"),
    "thr": ("perf/pcg/results/threshold.json",
            "python3 -I perf/pcg/bench.py --ny 32 48 64 96 128 --threads 1 2 4 8 --rounds 9 --witness $W "
            "--out new-threshold.json"),
    "port": ("portability/results/linux-x86_64-integrated.json",
             "python3 -I portability/run.py --repeat 2 --out integrated.json"),
    "bar": ("benchmarks/results/linux-x86_64-318f9fc.json",
            "make bar && python3 benchmarks/bench.py --output benchmarks/results/bar.new.json "
            "# mesure historique séquentielle sur 318f9fc ; sortie redirigée vers un fichier distinct"),
    "direct": ("fem/DIRECT.md", "make -C fem bench"),
    "cmpmd": ("comparisons/README.md", "/usr/bin/python3 -B comparisons/run.py --bending 12 16 20"),
    "cases": (CASES, "saisie manuelle depuis les publications citées"),
}

SOURCE_KIND = {
    # Rejeu sur copie vierge vers un fichier distinct (ou tests/vérifications sans écrasement)
    "bend": "replay",
    "thermo": "replay",
    "bilayer": "replay",
    "bilayer_note": "replay",
    "dynamic": "replay",
    "contact": "replay",
    "contact_note": "replay",
    "scenarios": "replay",
    "external": "replay",
    "study": "replay",
    "finite": "replay",
    "finite_note": "replay",
    "cohesive": "replay",
    "cohesive_ref": "replay",
    "damage_note": "replay",
    "plastic": "replay",
    "chain": "replay",
    "cmp": "replay",
    "cmpmd": "replay",
    "m2di": "replay",
    "ny384": "replay",
    "ny512": "replay",
    "ny768": "replay",
    "pause": "replay",
    "pause_gate": "replay",
    "scale_note": "replay",
    "par128": "replay",
    "par256": "replay",
    "par_note": "replay",
    "reinforced_note": "replay",
    "port": "replay",
    "spatial_note": "replay",
    "uncertainty_note": "replay",
    "uncertainty_replay_note": "replay",
    "uncertainty_replay": "replay",
    # Commandes historiques figées (révision, campagne ou sorties externes antérieures)
    "c3m": "historical",
    "s3d": "historical",
    "m2d": "historical",
    "m2dv": "historical",
    "t256": "historical",
    "thr": "historical",
    "bar": "historical",
    "direct": "historical",
    "refine": "historical",
    "spatial": "historical",
    "uncertainty": "historical",
    # Archives, manifestes et preuves compactes non rejouables
    "s3dh": "archive",
    "m2di_pre_ranking": "archive",
    "bend_pre_ranking": "archive",
    "le1_pre_ranking": "archive",
    "bilayer_pre_ranking": "archive",
    "thermo_pre_ranking": "archive",
    "m2di_pre_triples": "archive",
    "bend_pre_triples": "archive",
    "le1_pre_triples": "archive",
    "bilayer_pre_triples": "archive",
    "thermo_pre_triples": "archive",
    "m2di_pre_spectral": "archive",
    "bend_pre_spectral": "archive",
    "le1_pre_spectral": "archive",
    "bilayer_pre_spectral": "archive",
    "thermo_pre_spectral": "archive",
    "m2di_old": "archive",
    "bend_old": "archive",
    "le1_old": "archive",
    "bilayer_old": "archive",
    "thermo_old": "archive",
    "spatial_h8": "archive",
    "uncertainty_provenance": "archive",
    "uncertainty_replay_minimal": "archive",
    "h8_bisect1": "archive",
    "h8_bisect2": "archive",
    "h8_bisect3": "archive",
    "h8_refinement_readme": "archive",
    "h8_bisect2_note": "archive",
    "h8_bisect3_note": "archive",
    "tie2d_proof": "archive",
    "tie2d_results": "archive",
    "tie2d_readme": "archive",
    "wu_public_source": "archive",
    "exploratory_aggregates": "archive",
    "exploratory_notice": "archive",
    "ny1024": "archive",
    "par512": "archive",
    "cases": "archive",
}

KIND_LABELS = {
    "replay": "rejeu sur copie vierge (fichier distinct)",
    "historical": "commande historique figée",
    "archive": "archive non rejouable",
}


def source_kind(key):
    if key.startswith("public"):
        return "replay"
    claim(key in SOURCE_KIND, f"la source {key} est classée dans SOURCE_KIND")
    return SOURCE_KIND[key]


def _join_continuations(text):
    """Joint les continuations shell `\\` en fin de ligne."""
    return re.sub(r"\\\r?\n\s*", " ", text)


def _strip_shell_comments(text):
    """Retire les commentaires `# ...` en fin de ligne hors guillemets."""
    lines = []
    for line in text.splitlines():
        in_single = in_double = False
        cut = len(line)
        for i, ch in enumerate(line):
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif ch == "#" and not in_single and not in_double and (i == 0 or line[i - 1].isspace()):
                cut = i
                break
        lines.append(line[:cut])
    return "\n".join(lines)


def _expand_shell_vars(command, env=None):
    """Développe les affectations shell simples `var=valeur` dans une commande ou un bloc."""
    variables = dict(env or {})
    for match in re.finditer(
            r"(?:^|[;&\s])([A-Za-z_][A-Za-z0-9_]*)=([^\s;&\"']+|\"[^\"]*\"|'[^']*')", command):
        name, raw = match.group(1), match.group(2)
        variables[name] = raw.strip("\"'")
    expanded = command
    for name, value in variables.items():
        expanded = expanded.replace(f"${{{name}}}", value).replace(f"${name}", value)
    return expanded, variables


def _unquote_token(token):
    return token.replace('"', "").replace("'", "")


def _command_output_targets(command, cwd="", env=None):
    """Retourne les chemins normalisés ciblés par --json/--output/--out ou redirection >/>|/>>."""
    cleaned = _strip_shell_comments(_join_continuations(command))
    expanded, variables = _expand_shell_vars(cleaned, env)
    cur_cwd = cwd
    targets = []
    for segment in re.split(r"(?:&&|\|\||[;\n])", expanded):
        cd_match = re.search(r"(?:^|\s)cd\s+([^\s;&]+)", segment)
        if cd_match:
            dest = _unquote_token(cd_match.group(1))
            cur_cwd = posixpath.normpath(posixpath.join(cur_cwd, dest)) if cur_cwd else posixpath.normpath(dest)
        for match in re.finditer(
                r"(?:--(?:json|output|out)(?:=|\s+)|>>?\s*\|?\s*)((?:\"[^\"]*\"|'[^']*'|[^\s;&|)]+)+)",
                segment):
            raw = _unquote_token(match.group(1))
            if not raw or raw.startswith("$"):
                continue
            joined = posixpath.join(cur_cwd, raw) if cur_cwd and not raw.startswith("/") else raw
            targets.append(posixpath.normpath(joined))
    return targets, cur_cwd, variables


def _check_executable_block(text, label, proof_paths, norm_path=None):
    cleaned = _strip_shell_comments(_join_continuations(text))
    targets, _, _ = _command_output_targets(cleaned)
    if norm_path is not None:
        claim(norm_path not in targets,
              f"la commande de {label} n'écrit pas directement dans le fichier de preuve {norm_path}")
    for target in targets:
        claim(target not in proof_paths,
              f"la commande de {label} n'écrase pas le fichier de preuve {target}")
    expanded, _ = _expand_shell_vars(cleaned)
    cur_cwd = ""
    for segment in re.split(r"(?:&&|\|\||[;\n])", expanded):
        cd_match = re.search(r"(?:^|\s)cd\s+([^\s;&]+)", segment)
        if cd_match:
            dest = _unquote_token(cd_match.group(1))
            cur_cwd = posixpath.normpath(posixpath.join(cur_cwd, dest)) if cur_cwd else posixpath.normpath(dest)
        is_cmp_run = ("comparisons/run.py" in segment
                      or (cur_cwd == "comparisons" and re.search(r"\brun\.py\b", segment)))
        if is_cmp_run and not any(flag in segment for flag in ("--bending", "--export", "--external")):
            claim("--json" in segment and "comparisons/results.json" not in targets,
                  f"comparisons/run.py ({label}) précise --json vers un fichier distinct")
        is_bar_bench = ("benchmarks/bench.py" in segment
                        or (cur_cwd == "benchmarks" and re.search(r"\bbench\.py\b", segment)))
        if is_bar_bench:
            claim("--output" in segment and "benchmarks/results/linux-x86_64-318f9fc.json" not in targets,
                  f"benchmarks/bench.py ({label}) précise --output vers un fichier distinct")
        is_cast3m = ("comparisons/cast3m.py" in segment
                     or (cur_cwd == "comparisons" and re.search(r"\bcast3m\.py\b", segment)))
        if is_cast3m:
            claim(not re.search(r"\bcast3m\.py\b[^;&\n]*\bcompare\b", segment),
                  f"cast3m.py ({label}) n'invoque pas compare qui écrase cast3m_results.json")


def check_source_commands(used_keys, page_html):
    """Vérifie qu'aucune commande affichée (SOURCES ou <pre>) n'écrase un fichier de preuve."""
    proof_paths = {posixpath.normpath(v[0]) for v in SOURCES.values()}
    for key in used_keys:
        path, cmd = SOURCES[key]
        norm_path = posixpath.normpath(path)
        kind = source_kind(key)
        claim(kind in KIND_LABELS, f"catégorie de source connue pour {key}")
        if kind == "archive":
            claim(not re.search(r"\b(?:python3|make)\b|bench\.py|measure\.py|work\.py|run\.py|replay\.py", cmd),
                  f"l'archive non rejouable {key} ne suggère aucune commande d'exécution")
            continue
        _check_executable_block(cmd, key, proof_paths, norm_path=norm_path)
        if "comparisons/cast3m.py" in cmd:
            claim("verify" in cmd and "sans écrire comparisons/cast3m_results.json" in cmd,
                  f"cast3m.py ({key}) précise que verify n'écrit pas comparisons/cast3m_results.json")
    for pre in re.findall(r"<pre[^>]*>(.*?)</pre>", page_html, re.S):
        _check_executable_block(html.unescape(pre), "<pre>", proof_paths)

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
SOLVER_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood", "plane/src/*.blood")
THERMAL_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood", "thermal/src/*.blood")
ALL_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood", "plane/src/*.blood", "thermal/src/*.blood")
# Empreintes des sources au moment des mesures linéaires historiques (flexion, LE1,
# thermoélastique, bicouche). thermal/src a évolué en publications 44 et 45, puis
# plane/src/at2_spectral.blood a évolué avec la correction d'itéré AT2 spectral, sans
# rejeu de ces mesures : les résultats conservent donc ces empreintes historiques, et
# chaque enregistrement est comparé exactement à l'empreinte épinglée correspondante.
HISTORICAL_PLANE_SOURCES = (
    "workspace.blood",
    "fem/balance.blood", "fem/components.blood", "fem/direct.blood",
    "fem/direct_tests.blood", "fem/package.blood", "fem/parallel.blood",
    "fem/rank.blood", "fem/report.blood", "fem/solve.blood", "fem/sparse.blood",
    "fem/text.blood", "fem/wide.blood",
    "plane/src/at2.blood", "plane/src/at2_coupled.blood",
    "plane/src/at2_coupled_tests.blood", "plane/src/at2_solve.blood",
    "plane/src/at2_solve_tests.blood", "plane/src/at2_spectral.blood",
    "plane/src/at2_spectral_tests.blood", "plane/src/at2_split.blood",
    "plane/src/at2_split_tests.blood", "plane/src/at2_tests.blood",
    "plane/src/contact.blood", "plane/src/coupling.blood",
    "plane/src/element.blood", "plane/src/equilibrium.blood",
    "plane/src/hyperelastic.blood", "plane/src/input.blood",
    "plane/src/main.blood", "plane/src/mazars.blood",
    "plane/src/mazars_tests.blood", "plane/src/mechanism.blood",
    "plane/src/model.blood", "plane/src/nonlinear.blood",
    "plane/src/package.blood", "plane/src/plane_strain.blood",
    "plane/src/plane_strain_tests.blood", "plane/src/plastic_tests.blood",
    "plane/src/plasticity.blood",
)
HISTORICAL_PLANE_SOURCES_SHA256 = (
    "a5ae2b19745a2a3b8aac4e397843529c78ed90b020a8727875674de84dd61497")
HISTORICAL_THERMAL_SOURCES_SHA256 = (
    "3ef2df2527c95048fe2ed1574a7e7c52b7ed2a3f22a563d939c3ff433bb8680a")
HISTORICAL_ALL_SOURCES_SHA256 = (
    "fbec1a2e5bf3a2442271e220f66de4eb696e43b4da36a76ee2f4cf935c0f3260")


def esc(text):
    return html.escape(str(text), quote=True)


def claim(condition, sentence):
    if not condition:
        raise SystemExit("les résultats ne soutiennent plus cette phrase : " + sentence)


def source_files(root, patterns):
    """Chemins relatifs des sources du moteur pour une liste de motifs."""
    root = Path(root)
    files = []
    for pattern in patterns:
        found = sorted(p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file())
        claim(found, f"les sources publiées existent pour {pattern}")
        files += found
    return files


def sources_sha256(root, patterns):
    """Empreinte chemin, longueur, contenu identique aux bancs de validation."""
    digest = hashlib.sha256()
    for name in source_files(root, patterns):
        content = (Path(root) / name).read_bytes()
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


def solver_source_files(root):
    """Chemins relatifs des sources du moteur, dans l'ordre de bending.py."""
    return source_files(root, SOLVER_SOURCE_PATTERNS)


def solver_sources_sha256(root):
    """Empreinte identique à plane/validation/bending.py : chemin, longueur, contenu."""
    return sources_sha256(root, SOLVER_SOURCE_PATTERNS)


def thermal_sources_sha256(root):
    return sources_sha256(root, THERMAL_SOURCE_PATTERNS)


def all_sources_sha256(root):
    return sources_sha256(root, ALL_SOURCE_PATTERNS)


def all_source_files(root):
    return source_files(root, ALL_SOURCE_PATTERNS)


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
        """Un nombre d'un fichier JSON. `op` : ratio (path/other), mib, pct, ns, mega, milli, mm, micro."""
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
        elif op == "kilo":
            value = value / 1e3
        elif op == "milli":
            value = value * 1e3
        elif op == "mm":
            value = value * 1e3
        elif op == "giga":
            value = value / 1e9
        elif op == "micro":
            value = value * 1e6
        self.ref(key)
        return (f'<data value="{value!r}" data-s="{key}" data-p="{esc(path)}" data-op="{op}">'
                f"{fmt(value, kind)}</data>")

    def s(self, key, path):
        """Une chaîne d'un fichier JSON (version, date, matériel)."""
        self.ref(key)
        return f'<data value="{esc(self.get(key, path))}" data-s="{key}" data-p="{esc(path)}" data-op="str">' \
               f"{esc(self.get(key, path))}</data>"

    def lit(self, key, literal, shown=None):
        """Un nombre écrit tel quel dans un fichier Markdown ; `shown` force l'affichage."""
        claim(literal in self.text(key), f"« {literal} » figure dans {SOURCES[key][0]}")
        self.ref(key)
        display = literal.replace('.', ',') if shown is None else shown
        return (f'<data value="{esc(literal)}" data-s="{key}" data-p="" data-op="lit">'
                f"{esc(display)}</data>")


def digest_prefix(d, key, path):
    """Empreinte d'un JSON, affichée sur ses seize premiers caractères."""
    value = d.get(key, path)
    d.ref(key)
    return (f'<code><data value="{esc(value)}" data-s="{key}" data-p="{esc(path)}" '
            f'data-op="str">{esc(value[:16])}</data></code>')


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
         f'{d.n("m2di", "levels/1/free_dofs")} DDL libres sous Linux, moteur intégré, quatre tâches demandées',
         "un seul essai partagé, sans mesure des tâches actives ni d'accélération"],
        ["Couplage thermique vers mécanique T3",
         "dilatation libre, empêchée et gradient homogène à un matériau, puis bicouche à deux matériaux, sur quatre niveaux",
         "unidirectionnel, T3 en contraintes planes seulement"],
        ["Mesures sur Mac (Apple Silicon)", "aucune", "rien n'est mesuré nativement"],
        ["GPU", "opérateur Vulkan en double précision et deux essais PCG hybrides sur carte Radeon", "un essai par taille hybride, aucune accélération démontrée"],
        ["Non-linéaire", "point matériel plastique uniaxial et barre élastoplastique 1D en série avec API Python",
         "études chiffrées limitées à la barre et au point matériel pour la plasticité"],
        ["Contact unilatéral à deux butées",
         "barre élastique à deux butées rigides sans frottement, cycle de charge et précharge partagée",
         "unidimensionnel, côté positif, géométrie fixe, sans ordre spatial"],
        ["Grandes déformations hyperélastiques",
         "barre hétérogène à trois éléments en série, deux rampes, travail quadratique vérifié",
         "étude du travail sur la barre seule, sans contact ni dynamique"],
        ["Endommagement cohésif en mode I",
         "barre élastique à interface fixe bilinéaire, décharges sécantes, dix trajets sur trois maillages",
         "interface fixe, aucune propagation spatiale, stabilité sous déplacement seulement"],
        ["Dynamique", "vibration longitudinale du premier mode libre d'une barre homogène, schéma de Newmark",
         "sans amortissement ni réponse forcée, modes supérieurs non étudiés"],
    ])
    return f"""
<section id="resume"><h2>Résumé</h2>
<p>Catory est un solveur d'éléments finis en cours de développement, écrit en Blood : barre 1D,
élasticité plane en contraintes planes (T3), élasticité 3D (T4) et conduction stationnaire
(T3, T4). Cet article rassemble les vérifications et les mesures <strong>enregistrées</strong>.
Sur des problèmes à solution connue, les ordres de convergence observés approchent ceux attendus des
éléments linéaires, avec un retard pour les T4 en flexion. Un cube 3D de
{d.n("s3d", f"stages/{last}/figures/free_dofs")} degrés de liberté libres a été résolu et contrôlé.
En 2D, une flexion pure à {d.n("m2di", "levels/1/free_dofs")} DDL libres a été mesurée une fois sur le
moteur intégré sous Linux avec quatre tâches demandées, sans en déduire d'accélération.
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
La barre élastoplastique unidimensionnelle en série est par ailleurs validée contre une
référence rationnelle exacte, avec une API Python immuable.
Une barre hyperélastique hétérogène unidimensionnelle vérifie la loi et sa tangente sur deux rampes,
avec une quadrature du travail du second ordre à maillage fixe. Un contact unilatéral à deux butées
rigides reproduit le cycle analytique et le partage d'une précharge élastique. La vibration
longitudinale d'une barre encastrée converge au second ordre en espace et en temps pour son premier
mode libre. Ces trois validations restent unidimensionnelles et leurs limites propres figurent
ci-dessous. Une interface cohésive fixe en mode I complète ce tableau unidimensionnel : le dommage
irréversible, les décharges et la rupture sur dix trajets répétés sur trois maillages sont
reproduits sur {d.lit("cohesive_ref", "6 195 états")}, avec une dissipation finale de
{d.lit("cohesive_ref", "0,5")} J.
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
    claim(d.get("bend", "environment/solver_sources_sha256")
          == HISTORICAL_PLANE_SOURCES_SHA256,
          "l'empreinte des sources de flexion correspond aux sources mesurées historiques plane et fem")
    bend_binary = d.get("bend", "environment/solver_binary_sha256")
    claim(isinstance(bend_binary, str) and re.fullmatch("[0-9a-f]{64}", bend_binary)
          and bend_binary != "0" * 64, "empreinte binaire de flexion valide")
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
    claim(d.get("thermo", "environment/plane_sources_sha256")
          == HISTORICAL_PLANE_SOURCES_SHA256
          and d.get("thermo", "environment/thermal_sources_sha256")
          == HISTORICAL_THERMAL_SOURCES_SHA256
          and d.get("thermo", "environment/solver_sources_sha256")
          == HISTORICAL_ALL_SOURCES_SHA256,
          "les empreintes des sources thermoélastiques correspondent aux sources mesurées historiques plane, fem et thermiques")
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
en PCG et en LDLᵀ. Les deux binaires Blood sont reconstruits depuis les sources mesurées dont les empreintes
sont enregistrées (sources plan et fem historiques antérieures à la correction d'itéré <code>AT2</code>
spectral, sources thermiques de la publication quarante, avant les évolutions de performance des
publications quarante-quatre et quarante-cinq) ; ces mesures n'ont pas été rejouées depuis. Les
appuis sont explicites : trois composantes seulement en dilatation libre,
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
    claim(d.get(key, "environment/plane_sources_sha256")
          == HISTORICAL_PLANE_SOURCES_SHA256
          and d.get(key, "environment/thermal_sources_sha256")
          == HISTORICAL_THERMAL_SOURCES_SHA256
          and d.get(key, "environment/solver_sources_sha256")
          == HISTORICAL_ALL_SOURCES_SHA256,
          "les empreintes des sources bicouche correspondent aux sources mesurées historiques plane, fem et thermiques")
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
python3 -I -B plane/validation/bilayer/measure.py --json plane/validation/bilayer/results.new.json
python3 -m unittest discover -s plane/validation/bilayer -v
PYTHONPATH=python python3 python/examples/bilayer.py bilayer.vtu</pre>
<p>La commande <code>measure.py</code> écrit dans un fichier distinct
(<code>plane/validation/bilayer/results.new.json</code>) sans écraser la référence ; la suite
<code>unittest</code> relit le fichier de référence <code>plane/validation/bilayer/results.json</code>
et non le fichier <code>.new.json</code>.</p>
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


CHAIN_CASE_NAMES = (
    "cycle_reference", "cycle_reference_grossier", "cycle_deux_sections",
    "cycle_deux_sections_permute", "cycle_reference_subdivise",
    "cycle_deux_sections_subdivise", "extrema_subdivise",
)
CHAIN_REFINEMENT_PARTS = (2, 3, 4, 8, 16, 32, 64, 128)
CHAIN_REFINEMENT_BASES = ("cycle_reference", "cycle_deux_sections")
CHAIN_ERROR_KEYS = (
    "cumulative_dissipation_error_scaled", "displacement_error_scaled",
    "element_alpha_error_scaled", "element_cumulative_dissipation_error_scaled",
    "element_eps_p_error_scaled", "element_force_error_scaled",
    "element_step_dissipation_error_scaled", "element_stored_energy_error_scaled",
    "element_strain_error_scaled", "element_stress_error_scaled",
    "element_sum_consistency_error_scaled", "element_tangent_error_scaled",
    "element_yield_error_scaled", "equilibrium_element_error_scaled",
    "equilibrium_reaction_error_scaled", "exact_work_error_scaled",
    "force_error_scaled", "interface_displacement_error_scaled",
    "newton_residual_error_scaled", "node_displacement_error_scaled",
    "node_x_error_scaled", "reaction_error_scaled", "step_dissipation_error_scaled",
    "stored_energy_error_scaled", "tangent_stiffness_error_scaled",
    "trapezoid_work_error_scaled",
)
CHAIN_THRESHOLDS = {
    "cumulative_dissipation_error_scaled": 1e-12,
    "displacement_error_scaled": 1e-12,
    "element_alpha_error_scaled": 1e-12,
    "element_cumulative_dissipation_error_scaled": 1e-12,
    "element_eps_p_error_scaled": 1e-12,
    "element_force_error_scaled": 1e-12,
    "element_step_dissipation_error_scaled": 1e-12,
    "element_stored_energy_error_scaled": 1e-12,
    "element_strain_error_scaled": 1e-12,
    "element_stress_error_scaled": 1e-12,
    "element_sum_consistency_error_scaled": 1e-12,
    "element_tangent_error_scaled": 1e-12,
    "element_yield_error_scaled": 1e-12,
    "equilibrium_element_error_scaled": 1e-12,
    "equilibrium_reaction_error_scaled": 1e-12,
    "exact_work_error_scaled": 1e-12,
    "force_error_scaled": 1e-12,
    "interface_displacement_error_scaled": 1e-12,
    "iterations_max": 60,
    "newton_residual_error_scaled": 1e-9,
    "node_displacement_error_scaled": 1e-12,
    "node_x_error_scaled": 1e-12,
    "reaction_error_scaled": 1e-12,
    "refinement_min_elements": 128,
    "regime_mismatch_count_max": 0,
    "step_dissipation_error_scaled": 1e-12,
    "stored_energy_error_scaled": 1e-12,
    "subdivision_displacement_gap_scaled": 1e-12,
    "subdivision_energy_gap_scaled": 1e-12,
    "subdivision_force_gap_scaled": 1e-12,
    "subdivision_node_position_gap_scaled": 1e-12,
    "subdivision_regime_mismatch_count_max": 0,
    "subdivision_state_gap_scaled": 1e-12,
    "subdivision_stress_gap_scaled": 1e-12,
    "subdivision_tangent_gap_scaled": 1e-12,
    "tangent_stiffness_error_scaled": 1e-12,
    "trapezoid_mismatch_min_J": 1e-6,
    "trapezoid_work_error_scaled": 1e-12,
}
CHAIN_COMMANDS = [
    "make -C plastic plastic",
    "python3 -I plastic/chain_validation/measure.py --json plastic/chain_validation/results.json",
    "python3 -m unittest discover -s plastic/chain_validation -v",
]
CHAIN_SOURCES = [
    "plastic/workspace.blood", "plastic/src/chain_main.blood",
    "plastic/src/constitutive.blood", "plastic/src/input.blood",
    "plastic/src/main.blood", "plastic/src/package.blood",
]
CHAIN_REFERENCE_METHOD = (
    "retour élastoplastique rationnel exact, équilibre de série par "
    "combinaisons de régimes, travail intégré par segments aux seuils"
)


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
python3 -I plastic/validation/measure.py --json plastic/validation/results.new.json
python3 -m unittest discover -s plastic/validation -v
PYTHONPATH=python python3 python/examples/plastic_cycle.py cycle.vtu</pre>
<p>La mesure écrit dans un fichier distinct (<code>plastic/validation/results.new.json</code>) sans
écraser la référence ; la suite <code>unittest</code> relit et recontrôle le fichier de référence
<code>plastic/validation/results.json</code> (dont la commande historique attestée reste conservée dans
le rapport), pas le fichier <code>.new.json</code>.</p>
</section>"""


CUBE_LIMITS = {
    "free_residual": 1e-8, "declared_residual": 1e-8, "displacement_max": 1e-6,
    "stress_exact": 1e-5, "stress_recomputed": 1e-7, "reaction_exact": 1e-5,
    "reaction_recomputed": 1e-7, "force_balance": 1e-7, "moment_balance": 1e-7,
    "volume": 1e-10, "load": 1e-10,
}


def check_integrated_bending(d):
    key = "m2di"
    raw = d.data(key)

    def num(value, where):
        claim(isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value), where + " : nombre fini attendu")
        return float(value)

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
            claim(math.isfinite(node), where + " : nombre fini attendu")
        else:
            claim(False, where + " : type JSON inattendu")

    claim(isinstance(raw, dict), "le rapport intégré est un objet JSON")
    for field in ("case", "environment", "repeat", "load_average_before_after", "levels",
                  "failures", "passed"):
        claim(field in raw, f"le rapport intégré contient le champ {field}")
    finite(raw, key)
    claim(raw["passed"] is True and raw["failures"] == [], "la mesure intégrée réussit sans échec")
    claim(type(raw["repeat"]) is int and raw["repeat"] == 1,
          "la mesure intégrée est un seul essai par niveau")
    env = raw["environment"]
    claim(isinstance(env, dict), "l'environnement intégré est un objet")
    claim(env.get("requested_thread_environment") == {"CATORY_THREADS": 4, "BLOOD_THREADS": 4},
          "la mesure intégrée demande quatre tâches dans CATORY_THREADS et BLOOD_THREADS")
    claim(isinstance(env.get("kernel"), str) and env["kernel"].startswith("Linux "),
          "la mesure intégrée est sous Linux")
    digest = env.get("solver_binary_sha256")
    claim(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) is not None
          and digest != "0" * 64, "empreinte binaire intégrée valide")
    claim(env.get("solver_sources") == list(HISTORICAL_PLANE_SOURCES),
          "les sources intégrées listent les sources historiques workspace.blood, fem/*.blood et plane/src/*.blood")
    claim(env.get("solver_sources_sha256") == HISTORICAL_PLANE_SOURCES_SHA256,
          "l'empreinte des sources intégrées correspond aux sources mesurées historiques plane et fem")
    load = raw["load_average_before_after"]
    claim(isinstance(load, list) and len(load) == 2
          and all(isinstance(row, list) and len(row) == 3 for row in load),
          "les charges sur une minute avant et après sont enregistrées")

    case = raw["case"]
    claim(isinstance(case, dict), "le cas intégré est un objet")
    exact_energy = num(case.get("exact_strain_energy_J"), key + "/case/exact_strain_energy_J")
    claim(exact_energy > 0, "énergie exacte intégrée positive")

    levels = raw["levels"]
    claim(isinstance(levels, list) and len(levels) == 2,
          "les deux niveaux de la mesure intégrée sont présents")
    claim([level.get("ny") for level in levels if isinstance(level, dict)] == [256, 512],
          "les niveaux intégrés sont ny 256 puis 512")
    residuals = ("true_relative_residual", "reaction_max_over_half_edge_force",
                 "reported_reaction_gap_over_half_edge_force", "sum_fx_over_half_edge_force",
                 "sum_fy_over_half_edge_force", "sum_mz_over_moment",
                 "stress_vs_displacement_max_over_sigma_max")
    timings = ("wall_s", "cpu_s", "peak_rss_MiB")
    for index, (level, ny) in enumerate(zip(levels, (256, 512))):
        where = f"{key}/levels/{index}"
        claim(isinstance(level, dict), where + " : objet attendu")
        for field in ("nx", "ny", "nodes", "elements", "dofs", "free_dofs", "h_m",
                      "prescribed_u_error_max_m", "l2_u_m2", "l2_u_relative",
                      "l2_u_strain_part_m2", "l2_stress_Pa_m", "l2_stress_relative",
                      "strain_energy_J", "strain_energy_over_exact", "solver_iterations",
                      "solver_reported_residual", "identical_output_across_runs", "model_bytes",
                      *residuals, *timings):
            claim(field in level, f"{where} : champ {field} présent")
        nx = 2 * ny
        nodes = (nx + 1) * (ny + 1)
        elements = 2 * nx * ny
        dofs = 2 * nodes
        claim(level["nx"] == nx and level["ny"] == ny and level["nodes"] == nodes
              and level["elements"] == elements and level["dofs"] == dofs
              and level["free_dofs"] == dofs - 3, f"{where} : maillage et DDL attendus")
        claim(math.isclose(num(level["h_m"], where + "/h_m"), 1.0 / ny,
                           rel_tol=1e-12, abs_tol=0.0), f"{where} : pas de maillage attendu")
        claim(num(level["prescribed_u_error_max_m"], where + "/prescribed_u_error_max_m") == 0.0,
              f"{where} : valeurs imposées exactes")
        for name in residuals:
            value = num(level[name], where + "/" + name)
            claim(0.0 <= value <= 1e-8, f"{where}/{name} : résidu sous le seuil")
        energy = num(level["strain_energy_J"], where + "/strain_energy_J")
        ratio = num(level["strain_energy_over_exact"], where + "/strain_energy_over_exact")
        claim(energy > 0 and 0 < ratio <= 1.0 + 1e-8, f"{where} : énergie stockée bornée")
        claim(math.isclose(ratio, energy / exact_energy, rel_tol=1e-11, abs_tol=0.0),
              f"{where} : rapport d'énergie cohérent")
        iterations = num(level["solver_iterations"], where + "/solver_iterations")
        claim(iterations > 0 and iterations == int(iterations), f"{where} : itérations positives")
        reported = num(level["solver_reported_residual"], where + "/solver_reported_residual")
        true = num(level["true_relative_residual"], where + "/true_relative_residual")
        claim(reported > 0 and abs(reported - true) <= 0.01 * true + 1e-12,
              f"{where} : résidu annoncé cohérent avec le résidu vrai")
        claim(num(level["l2_u_relative"], where + "/l2_u_relative") > 0
              and num(level["l2_stress_relative"], where + "/l2_stress_relative") > 0,
              f"{where} : erreurs relatives positives")
        claim(level["identical_output_across_runs"] is True,
              f"{where} : sortie identique dans l'unique essai enregistré")
        claim(num(level["model_bytes"], where + "/model_bytes") > 0,
              f"{where} : taille de modèle positive")
        for name in timings:
            timing = level[name]
            claim(isinstance(timing, dict) and set(timing) == {"median", "min", "max"},
                  f"{where}/{name} : médiane, min et max présents")
            values = [num(timing[k], f"{where}/{name}/{k}") for k in ("min", "median", "max")]
            claim(values[0] > 0 and values[0] == values[1] == values[2],
                  f"{where}/{name} : un seul essai, trois valeurs égales et positives")
    ratio_h = math.log(levels[0]["h_m"] / levels[1]["h_m"])
    for name, source, low, high in (
            ("order_u", "l2_u_m2", 1.8, 2.2),
            ("order_u_strain_part", "l2_u_strain_part_m2", 1.8, 2.2),
            ("order_stress", "l2_stress_Pa_m", 0.9, 1.1)):
        value = num(levels[1][name], f"{key}/levels/1/{name}")
        computed = math.log(levels[0][source] / levels[1][source]) / ratio_h
        claim(math.isclose(value, computed, rel_tol=1e-9, abs_tol=1e-12),
              f"{name} : ordre recalculé depuis les erreurs successives")
        claim(low <= value <= high, f"{name} : ordre dans la plage admise")

    historical = d.data("m2dv")
    claim(isinstance(historical, dict) and historical.get("passed") is True
          and isinstance(historical.get("levels"), list) and len(historical["levels"]) == 2,
          "le contrôle historique à huit tâches reste disponible")
    expected_changes = {"reported_reaction_gap_over_half_edge_force",
                        "wall_s", "cpu_s", "peak_rss_MiB"}
    for index, (level, old) in enumerate(zip(levels, historical["levels"])):
        claim(isinstance(old, dict) and level.keys() == old.keys(),
              f"{key}/levels/{index} : mêmes champs que la mesure historique")
        changes = {name for name in level if level[name] != old[name]}
        claim(changes == expected_changes,
              f"{key}/levels/{index} : différences historiques inattendues "
              f"{sorted(changes ^ expected_changes)}")


def check_isolated_scale(d):
    rows = []
    for key, ny in (("ny384", 384), ("ny512", 512), ("ny768", 768), ("ny1024", 1024)):
        raw = d.data(key)
        claim(isinstance(raw, dict) and raw.get("schema") == "catory-phase5-scale-v1"
              and raw.get("kind") == "trial",
              f"{key} : rapport d'essai PCG isolé reconnu")
        claim(raw.get("passed") is True and raw.get("failures") == [],
              f"{key} : l'essai PCG isolé réussit sans échec")
        claim(raw.get("determinism_stdout_sha_equal") is True,
              f"{key} : contrôle interne de répétition de sortie vrai")
        env = raw.get("environment")
        claim(isinstance(env, dict) and env.get("blood_threads") == "1"
              and env.get("catory_threads") == "1"
              and isinstance(env.get("kernel"), str) and env["kernel"].startswith("Linux "),
              f"{key} : essai Linux séquentiel à un fil Blood")
        case = raw.get("case")
        claim(isinstance(case, dict) and case.get("ny") == ny,
              f"{key} : maillage attendu")
        nodes = (2 * ny + 1) * (ny + 1)
        elements = 2 * (2 * ny) * ny
        dofs = 2 * nodes
        claim(case.get("nx") == 2 * ny and case.get("nodes") == nodes
              and case.get("elements") == elements and case.get("dofs") == dofs
              and case.get("free_dofs") == dofs - 3 and case.get("rounds") == 1,
              f"{key} : géométrie, DDL libres et essai unique cohérents")
        samples = raw.get("samples")
        claim(isinstance(samples, list) and len(samples) == 1
              and isinstance(samples[0], dict), f"{key} : un seul échantillon")
        sample = samples[0]
        claim(sample.get("mode") == "stencil" and sample.get("ny") == ny
              and sample.get("nodes") == nodes and sample.get("elements") == elements
              and sample.get("dofs") == dofs and sample.get("free") == dofs - 3,
              f"{key} : échantillon conforme au cas")
        iterations = sample.get("iterations")
        claim(type(iterations) is int and iterations > 0, f"{key} : itérations positives")
        for field in ("wall_s", "cpu_s", "peak_rss_MiB"):
            value = sample.get(field)
            claim(type(value) in (int, float) and math.isfinite(value) and value > 0,
                  f"{key} : {field} positif et fini")
        true_residual = sample.get("true_relative_residual")
        reported = sample.get("reported_relative_residual")
        claim(type(true_residual) in (int, float) and math.isfinite(true_residual)
              and 0 < true_residual <= 1e-10
              and type(reported) in (int, float) and math.isfinite(reported)
              and 0 < reported <= 1e-10,
              f"{key} : résidus vrai et récursif sous 1e-10")
        passes = sample.get("passes")
        claim(isinstance(passes, list) and passes and passes == raw.get("passes_last"),
              f"{key} : trace des passes présente et cohérente")
        total = 0
        best = math.inf
        for index, trace in enumerate(passes):
            claim(isinstance(trace, dict) and trace.get("index") == index + 1,
                  f"{key} : numérotation des passes")
            pass_iterations = trace.get("pass_iterations")
            claim(type(pass_iterations) is int and pass_iterations > 0,
                  f"{key} : itérations de passe positives")
            total += pass_iterations
            claim(trace.get("total_iterations") == total,
                  f"{key} : cumul des itérations de passe")
            for field in ("reported_relative_residual", "true_relative_residual",
                          "best_true_relative_residual"):
                value = trace.get(field)
                claim(type(value) in (int, float) and math.isfinite(value) and value > 0,
                      f"{key} : {field} de passe positif et fini")
            best = min(best, trace["true_relative_residual"])
            claim(trace.get("best_true_relative_residual") == best,
                  f"{key} : meilleur résidu vrai de passe cohérent")
            claim(trace.get("status") in ("restart", "accept"),
                  f"{key} : statut de passe reconnu")
            expected_status = "accept" if index == len(passes) - 1 else "restart"
            claim(trace.get("status") == expected_status,
                  f"{key} : dernière passe acceptée et seules les précédentes relancées")
        last_pass = passes[-1]
        claim(total == iterations
              and last_pass.get("true_relative_residual") == true_residual
              and last_pass.get("reported_relative_residual") == reported,
              f"{key} : dernière passe conforme à l'échantillon")
        parsed = raw.get("parsed_last")
        validation = raw.get("validation_last")
        claim(isinstance(parsed, dict) and isinstance(validation, dict)
              and parsed.get("iterations") == iterations
              and parsed.get("true_relative_residual") == true_residual
              and parsed.get("reported_relative_residual") == reported
              and validation.get("passed") is True and validation.get("failures") == []
              and validation.get("checks", {}).get("witness_matches_analytic") is True,
              f"{key} : résultat analysé et validation indépendante cohérents")
        gap = validation.get("witness_analytic_max_relative_gap")
        claim(type(gap) in (int, float) and math.isfinite(gap) and 0 <= gap <= 0.005,
              f"{key} : témoins analytiques sous tolérance")
        prov = raw.get("provenance")
        claim(isinstance(prov, dict) and prov.get("pcg_source_unchanged") is True
              and prov.get("pcg_source_sha256") == prov.get("pcg_source_expected_sha256")
              and all(isinstance(prov.get(field), str)
                      and re.fullmatch("[0-9a-f]{64}", prov[field]) is not None
                      and prov[field] != "0" * 64
                      for field in ("pcg_source_sha256", "generated_source_sha256",
                                    "scale_binary_sha256")),
              f"{key} : source PCG inchangée et empreintes valides")
        rows.append([d.n(key, "case/ny"), d.n(key, "case/free_dofs"),
                     d.n(key, "samples/0/iterations"), d.n(key, "samples/0/wall_s", "f2"),
                     d.n(key, "samples/0/cpu_s", "f2"), d.n(key, "samples/0/peak_rss_MiB", "f1"),
                     d.n(key, "samples/0/true_relative_residual", "s3"),
                     d.n(key, "validation_last/witness_analytic_max_relative_gap", "s2"),
                     d.s(key, "environment/blood_threads")])
    return rows


def check_pause_gate(d):
    raw = d.data("pause")
    candidate = d.data("ny1024")
    baseline = d.data("ny768")
    claim(isinstance(raw, dict) and raw.get("schema") == "catory-phase5-scale-pause-v1"
          and raw.get("kind") == "pause-gate-before-10M",
          "la décision de PAUSE est un rapport de porte dédié")
    expected_thresholds = {
        "true_relative_residual_gt": 8e-11,
        "true_recursive_excess_gt": 5e-11,
        "passes_gt": 3,
        "stagnation": True,
        "iterations_gt": 30000,
        "time_s_gt": 3200.0,
        "peak_rss_MiB_gt": 250.0,
        "peak_rss_kib_gt": 256000,
        "normalized_reaction_band_vs_ny768": 0.2,
        "preflight_refused": True,
        "any_check_failed": True,
    }
    claim(raw.get("pause_thresholds") == expected_thresholds,
          "les seuils de PAUSE sont figés, temps et résidu compris")
    claim(raw.get("candidate_ny") == 1024 and raw.get("baseline_ny") == 768,
          "la porte compare les paliers ny1024 et ny768")
    claim(raw.get("decision") == "PAUSE" and raw.get("pause_required") is True,
          "la porte conclut PAUSE")
    claim(raw.get("authorizes_10m") is False
          and raw.get("automatic_10m_authorization") is False,
          "la porte de PAUSE n'autorise jamais automatiquement dix millions de DDL")
    claim(isinstance(raw.get("note"), str)
          and "Aucune autorisation automatique" in raw["note"],
          "la note de porte rappelle l'absence d'autorisation automatique")
    triggers = raw.get("triggers")
    labels = raw.get("trigger_labels")
    claim(triggers == ["stagnation", "iterations_above_30000",
                       "normalized_reaction_outside_20pct_vs_ny768"]
          and isinstance(labels, list) and len(labels) == len(triggers)
          and all(isinstance(label, str) and label for label in labels),
          "les trois motifs de PAUSE sont présents et décrits")
    criteria = raw.get("criteria")
    claim(isinstance(criteria, dict), "les critères de PAUSE sont détaillés")
    identity = criteria.get("report_identity")
    claim(isinstance(identity, dict) and identity.get("ok") is True
          and identity.get("expected_candidate_ny") == 1024
          and identity.get("expected_baseline_ny") == 768,
          "l'identité des rapports comparés est confirmée")
    for name in ("candidate_schema", "baseline_schema"):
        item = criteria.get(name)
        claim(isinstance(item, dict) and item.get("ok") is True
              and item.get("issue_count") == 0 and item.get("issues") == [],
              f"schéma du rapport {name} valide")
    for field in ("controls_failed", "baseline_controls_failed", "preflight_refused"):
        claim(criteria.get(field) is False, f"critère {field} non déclenché")
    for field in ("preflight_present_ok", "build_preflight_present_ok",
                  "baseline_preflight_present_ok", "baseline_build_preflight_present_ok"):
        claim(criteria.get(field) is True, f"critère {field} confirmé")
    cases = d.data("ny1024")["samples"][0]
    base = d.data("ny768")["samples"][0]
    residual = criteria.get("residual")
    claim(isinstance(residual, dict)
          and residual.get("true_relative_residual") == cases["true_relative_residual"]
          and residual.get("recursive_relative_residual") == cases["reported_relative_residual"]
          and residual.get("pause_true_residual") == 8e-11
          and residual.get("pause_excess_residual") == 5e-11
          and residual.get("true_above_limit") is False
          and residual.get("excess_above_limit") is False,
          "résidu vrai et excès de PAUSE conformes au rapport ny1024")
    excess = residual["excess_over_recursive"]
    recomputed = math.sqrt(max(0.0, residual["true_relative_residual"] ** 2
                               - residual["recursive_relative_residual"] ** 2))
    claim(math.isclose(excess, recomputed, rel_tol=1e-12, abs_tol=0.0)
          and residual["true_relative_residual"] <= 8e-11
          and excess <= 5e-11,
          "excès quadratique de PAUSE recalculé sous les seuils figés")
    passes = criteria.get("passes")
    statuses = [item["status"] for item in cases["passes"]]
    claim(isinstance(passes, dict) and passes.get("count") == len(cases["passes"])
          and passes.get("statuses") == statuses
          and passes.get("max_allowed") == 3
          and passes.get("more_than_3_passes") is False
          and passes.get("stagnation") is True
          and passes.get("non_improving") is True,
          "stagnation de PAUSE cohérente avec les passes ny1024")
    claim(cases["passes"][-2]["true_relative_residual"]
          > cases["passes"][-2]["best_true_relative_residual"],
          "la passe non améliorante est attestée par le rapport ny1024")
    iterations = criteria.get("iterations")
    claim(isinstance(iterations, dict)
          and iterations.get("value") == cases["iterations"]
          and iterations.get("triggered") is True
          and iterations["value"] > iterations["pause_above"]
          and iterations["pause_above"] == 30000,
          "déclenchement par les itérations cohérent avec ny1024")
    timing = criteria.get("time")
    claim(isinstance(timing, dict)
          and timing.get("guarded_monotonic_s") == cases["guarded_monotonic_s"]
          and timing.get("pause_above_s") == 3200.0
          and timing.get("triggered") is False
          and timing["max_wall_solve_or_guarded_s"] <= 3200.0,
          "critère de temps non déclenché sous le seuil figé")
    rss = criteria.get("rss")
    claim(isinstance(rss, dict)
          and rss.get("peak_rss_kib") == cases["peak_rss_kib"]
          and rss.get("peak_rss_MiB") == cases["peak_rss_MiB"]
          and rss.get("pause_above_kib") == 256000
          and rss.get("pause_above_MiB") == 250.0
          and rss.get("triggered") is False
          and rss["peak_rss_kib"] <= 256000,
          "critère de mémoire non déclenché sous le seuil figé")
    reactions = criteria.get("reactions")
    claim(isinstance(reactions, dict) and reactions.get("triggered") is True
          and reactions.get("band") == 0.2
          and reactions.get("candidate_over_ny_squared") is True
          and reactions.get("baseline_over_ny_squared") is True
          and set(reactions.get("keys", {})) == {"rx_middle_N", "ry_middle_N", "rx_top_N"},
          "critère des réactions normalisées déclenché")
    for name, item in reactions["keys"].items():
        cand_norm = d.get("ny1024", "parsed_last/reaction/" + name) / 1024 ** 2
        base_norm = d.get("ny768", "parsed_last/reaction/" + name) / 768 ** 2
        claim(math.isclose(item["candidate_normalized"], cand_norm,
                           rel_tol=1e-12, abs_tol=0.0)
              and math.isclose(item["baseline_normalized"], base_norm,
                               rel_tol=1e-12, abs_tol=0.0)
              and math.isclose(item["ratio_vs_ny768"],
                               cand_norm / base_norm, rel_tol=1e-12, abs_tol=0.0)
              and item["allowed_low"] == 0.8 and item["allowed_high"] == 1.2
              and item["triggered"] is True
              and not (item["allowed_low"] <= item["ratio_vs_ny768"] <= item["allowed_high"]),
              f"réaction normalisée {name} hors bande, cohérente avec les deux rapports")
    inputs = raw.get("inputs")
    claim(isinstance(inputs, dict), "la porte enregistre les entrées")
    for name, key in (("candidate", "ny1024"), ("baseline", "ny768")):
        path = d.root / SOURCES[key][0]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        claim(inputs.get(name + "_sha256") == digest
              and inputs.get(name + "_bytes") == len(path.read_bytes()),
              f"empreinte et taille du rapport {name} conformes")
    gate_path = d.root / SOURCES["pause_gate"][0]
    gate_digest = hashlib.sha256(gate_path.read_bytes()).hexdigest()
    claim(inputs.get("candidate") == "results/ny1024-trial-traced.json"
          and inputs.get("baseline") == "results/ny768-trial-traced.json"
          and inputs.get("pause_gate_sha256") == gate_digest,
          "entrées conformes et empreinte SHA de pause_gate.py égale au fichier réel")
    return raw


def check_parallel_prototype(d):
    raw = d.data("par512")
    reason = "t2 comparison to reference failed: ['witness_gap_tight']"
    claim(raw["kind"] == "ny512-thread-campaign" and raw["status"] == "partial_failed"
          and raw["partial"] is True and raw["completed"] is False
          and raw["passed"] is False and raw["stopped_on_first_failure"] is True
          and raw["failures"] == [reason] and raw["stopped_at"] == {
              "round": 1, "config": "t2", "stage": "comparison", "reason": reason}
          and set(raw["configs"]) == {"t1", "t2"} and raw["case"]["ny"] == 512
          and raw["partial_results"]["completed_configs"] == {"t1": 1, "t2": 1}
          and raw["determinism"]["repeatability_proven"] is False,
          "par512 : arrêt au premier écart à deux fils")
    trial = raw["configs"]["t2"]
    gaps = trial["samples_detail"][0]["comparison_to_reference"]["witness_gaps"]
    tol = raw["case"]["tol_witness"]
    claim(tol == 1e-10 and 0 < trial["true_relative_residual"] <= 1e-10
          and set(gaps) == {"left_mid", "right_mid", "left_bottom", "right_top", "center"}
          and gaps["left_bottom"] > tol
          and all(0 <= gap <= tol for name, gap in gaps.items() if name != "left_bottom"),
          "par512 : seul le témoin inférieur gauche dépasse la tolérance")

    tables = []
    for key, ny, rounds in (("par128", 128, 3), ("par256", 256, 1)):
        raw = d.data(key)
        claim(isinstance(raw, dict) and raw.get("schema") == "catory-phase5-parallel-v1"
              and raw.get("kind") in ("ny128-thread-campaign", "ny256-thread-campaign"),
              f"{key} : campagne du prototype parallèle reconnue")
        claim(raw.get("passed") is True and raw.get("failures") == [],
              f"{key} : la campagne parallèle réussit sans échec")
        case = raw.get("case")
        nodes = (2 * ny + 1) * (ny + 1)
        elements = 2 * (2 * ny) * ny
        dofs = 2 * nodes
        expected_tolerances = {
            "max_passes": 16, "max_stagnant_passes": 2,
            "tol_witness": 1e-10, "tol_reaction": 1e-10, "tol_energy": 1e-10,
            "tol_work": 1e-10, "tol_balance": 1e-10,
            "tol_true_residual_gap": 1e-12,
        }
        claim(isinstance(case, dict) and case.get("ny") == ny and case.get("nx") == 2 * ny
              and case.get("nodes") == nodes and case.get("elements") == elements
              and case.get("dofs") == dofs and case.get("free_dofs") == dofs - 3
              and case.get("rounds") == rounds
              and case.get("thread_counts") == [1, 2, 4, 8, 16]
              and case.get("one_complete_solve_per_process_per_config") is True
              and case.get("parallel_min_dofs") == 50000
              and all(case.get(name) == value
                      for name, value in expected_tolerances.items()),
              f"{key} : géométrie, tours, configurations et tolérances figées")
        env = raw.get("environment")
        claim(isinstance(env, dict) and isinstance(env.get("kernel"), str)
              and env["kernel"].startswith("Linux "),
              f"{key} : campagne sous Linux")
        prov = raw.get("provenance")
        claim(isinstance(prov, dict) and prov.get("reference_commit") ==
              "2c2c4fea9c17b8509d685f6e3676f296d11fb8a2",
              f"{key} : instantané de référence épinglé")
        for name in ("pinned_pcg_source", "pinned_scale_gen", "pinned_scale_tail",
                     "pinned_scale_preflight"):
            value = prov.get(name + "_sha256")
            expected = prov.get(name + "_expected_sha256")
            claim(isinstance(value, str) and value == expected
                  and re.fullmatch("[0-9a-f]{64}", value) is not None
                  and value != "0" * 64,
                  f"{key} : empreinte épinglée {name} vérifiée")
        claim(all(isinstance(prov.get(field), str)
                  and re.fullmatch("[0-9a-f]{64}", prov[field]) is not None
                  and prov[field] != "0" * 64
                  for field in ("scale_generated_source_sha256",
                                "parallel_generated_source_sha256",
                                "parallel_binary_sha256", "reference_binary_sha256")),
              f"{key} : empreintes de sources et binaires valides")
        reference = raw.get("reference")
        claim(isinstance(reference, dict) and reference.get("samples") == rounds,
              f"{key} : référence séquentielle avec le nombre de tours attendu")
        ref_timing = reference.get("timing")
        claim(isinstance(ref_timing, dict), f"{key} : temps de référence présents")
        for field in ("solve_ns", "total_ns", "wall_s", "RSS_MiB"):
            item = ref_timing.get(field)
            claim(isinstance(item, dict) and "median" in item
                  and type(item["median"]) in (int, float)
                  and math.isfinite(item["median"]) and item["median"] > 0,
                  f"{key} : référence {field} positive et finie")
        ref_iterations = reference.get("iterations")
        ref_true = reference.get("true_relative_residual")
        claim(type(ref_iterations) is int and ref_iterations > 0
              and type(ref_true) in (int, float) and 0 < ref_true <= 1e-10,
              f"{key} : référence convergée")
        ref_set = reference.get("stdout_sha256_set")
        claim(isinstance(ref_set, list) and len(ref_set) == 1
              and re.fullmatch("[0-9a-f]{64}", ref_set[0]) is not None
              and ref_set[0] != "0" * 64,
              f"{key} : empreinte de sortie de référence valide")
        configs = raw.get("configs")
        claim(isinstance(configs, dict)
              and set(configs) == {"t1", "t2", "t4", "t8", "t16"},
              f"{key} : configurations t1 à t16 présentes")
        gaps = ("witness_relative", "reaction_over_traction", "strain_energy_relative",
                "external_work_relative", "balance_scaled", "true_residual_abs")
        limits = (1e-10, 1e-10, 1e-10, 1e-10, 1e-10, 1e-12)
        rows = []
        for cfg in ("t1", "t2", "t4", "t8", "t16"):
            item = configs[cfg]
            requested = int(cfg[1:])
            claim(isinstance(item, dict) and item.get("requested_threads") == requested
                  and item.get("samples") == rounds and item.get("parallel_path") is (requested > 1),
                  f"{key}/{cfg} : configuration de fils conforme")
            detail = item.get("samples_detail")
            claim(isinstance(detail, list) and len(detail) == rounds
                  and [row.get("round") for row in detail] == list(range(1, rounds + 1))
                  and all(row.get("requested_threads") == requested for row in detail),
                  f"{key}/{cfg} : essais détaillés du nombre de tours")
            tasks = item.get("tasks_actual")
            claim(isinstance(tasks, dict) and tasks.get("max") == requested
                  and all(type(tasks.get(field)) is int and 1 <= tasks[field] <= requested
                          for field in ("apply", "update", "reduce")),
                  f"{key}/{cfg} : tâches réelles bornées par la demande")
            timing = item.get("timing")
            claim(isinstance(timing, dict), f"{key}/{cfg} : temps présents")
            for field in ("solve_ns", "total_ns", "wall_s", "RSS_MiB"):
                value = timing.get(field)
                claim(isinstance(value, dict) and "median" in value
                      and type(value["median"]) in (int, float)
                      and math.isfinite(value["median"]) and value["median"] > 0,
                      f"{key}/{cfg} : {field} médian positif et fini")
                group = "timing" if field.endswith("_ns") else "cost"
                name = "peak_rss_MiB" if field == "RSS_MiB" else field
                samples = [row.get(group, {}).get(name) for row in detail]
                claim(all(type(x) in (int, float) and math.isfinite(x) and x > 0
                          for x in samples), f"{key}/{cfg} : {field} détaillé valide")
                ordered = sorted(samples)
                claim((value.get("min"), value["median"], value.get("max")) ==
                      (ordered[0], ordered[rounds // 2], ordered[-1]),
                      f"{key}/{cfg} : {field} conforme aux essais détaillés")
            if requested > 1:
                for label, field in (("solve", "solve_ns"), ("total", "total_ns"), ("wall", "wall_s")):
                    ratio = configs["t1"]["timing"][field]["median"] / timing[field]["median"]
                    claim(item.get("speedup_vs_t1", {}).get(label) == round(ratio, 4),
                          f"{key}/{cfg} : gain {label} conforme aux médianes")
            iterations = item.get("iterations")
            true_residual = item.get("true_relative_residual")
            reported = item.get("reported_relative_residual")
            claim(type(iterations) is int and iterations > 0
                  and type(true_residual) in (int, float) and math.isfinite(true_residual)
                  and 0 < true_residual <= 1e-10
                  and type(reported) in (int, float) and math.isfinite(reported)
                  and 0 < reported <= 1e-10,
                  f"{key}/{cfg} : convergence dans les seuils")
            passes = item.get("passes_last")
            claim(isinstance(passes, list) and passes
                  and sum(p.get("pass_iterations", 0) for p in passes) == iterations
                  and passes[-1].get("status") == "accept"
                  and passes[-1].get("true_relative_residual") == true_residual,
                  f"{key}/{cfg} : trace de passes acceptée cohérente")
            hashes = item.get("stdout_sha256_set")
            claim(isinstance(hashes, list) and len(hashes) == 1
                  and re.fullmatch("[0-9a-f]{64}", hashes[0]) is not None
                  and hashes[0] != "0" * 64,
                  f"{key}/{cfg} : une empreinte de sortie unique et valide")
            worst = item.get("worst_gaps_vs_reference")
            claim(isinstance(worst, dict), f"{key}/{cfg} : écarts à la référence présents")
            for field, limit in zip(gaps, limits):
                value = worst.get(field)
                claim(type(value) in (int, float) and math.isfinite(value)
                      and 0 <= value <= limit,
                      f"{key}/{cfg} : écart {field} sous tolérance")
            if requested == 1:
                claim(all(worst[field] == 0 for field in gaps),
                      f"{key}/{cfg} : le chemin à un fil reproduit exactement la référence")
            rows.append([
                d.n(key, f"configs/{cfg}/requested_threads"),
                d.n(key, f"configs/{cfg}/tasks_actual/max"),
                d.n(key, f"configs/{cfg}/timing/solve_ns/median", "f3", "ns"),
                d.n(key, "configs/t1/timing/solve_ns/median", "f2", "ratio",
                    f"configs/{cfg}/timing/solve_ns/median"),
                d.n(key, f"configs/{cfg}/timing/RSS_MiB/median", "f1"),
                d.n(key, f"configs/{cfg}/iterations"),
                d.n(key, f"configs/{cfg}/true_relative_residual", "s3"),
            ])
        if ny == 128:
            claim(configs["t2"]["timing"]["solve_ns"]["median"]
                  > configs["t1"]["timing"]["solve_ns"]["median"],
                  f"{key} : à deux fils la médiane résolution dépasse celle du fil unique")
        claim(configs["t16"]["timing"]["solve_ns"]["median"]
              < configs["t1"]["timing"]["solve_ns"]["median"],
              f"{key} : seize fils plus rapides que le fil unique sur la résolution")
        determinism = raw.get("determinism")
        parallel_hash = determinism.get("parallel_configs_2_16_stdout_sha256")
        claim(isinstance(determinism, dict)
              and determinism.get("per_config_stdout_sha_equal") is True
              and determinism.get("parallel_configs_2_16_single_sha") is True
              and determinism.get("t1_matches_reference_numerically") is True
              and isinstance(parallel_hash, str)
              and re.fullmatch("[0-9a-f]{64}", parallel_hash) is not None
              and parallel_hash != "0" * 64
              and configs["t2"]["stdout_sha256_set"] == [parallel_hash]
              and configs["t4"]["stdout_sha256_set"] == [parallel_hash]
              and configs["t8"]["stdout_sha256_set"] == [parallel_hash]
              and configs["t16"]["stdout_sha256_set"] == [parallel_hash],
              f"{key} : déterminisme par configuration et sortie commune deux à seize fils")
        claim(determinism.get("reference_stdout_sha256_set") == ref_set,
              f"{key} : empreinte de référence cohérente")
        tables.append(rows)
    return tables


def scale(d):
    isolated_rows = check_isolated_scale(d)
    check_pause_gate(d)
    parallel128_rows, parallel256_rows = check_parallel_prototype(d)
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
    out.append(f"""<h3>2D, mesures historiques avant la fusion des solveurs</h3>
<p>Flexion pure, {d.n("m2dv", "levels/1/elements")} triangles et {d.n("m2dv", "levels/1/free_dofs")} DDL
libres. Ces exécutions historiques précèdent l'intégration du solveur direct et du choix de solveur ;
leurs fichiers sont conservés. Le moteur intégré est mesuré ci-dessous.</p>""")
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
<h3>2D, moteur intégré sous Linux, quatre tâches demandées</h3>""")
    integrated_rows = []
    for i in range(2):
        p = f"levels/{i}/"
        integrated_rows.append([
            d.n("m2di", p + "ny"),
            d.n("m2di", p + "free_dofs"),
            d.n("m2di", p + "solver_iterations"),
            d.n("m2di", p + "wall_s/median", "f2"),
            d.n("m2di", p + "cpu_s/median", "f2"),
            d.n("m2di", p + "peak_rss_MiB/median", "f1"),
            d.n("m2di", p + "true_relative_residual", "s3"),
            d.n("m2di", p + "l2_u_relative", "s3"),
            d.n("m2di", p + "l2_stress_relative", "s3"),
            d.n("m2di", p + "strain_energy_over_exact", "f6"),
        ])
    out.append(f"""<p>Le même cas de flexion pure a été remesuré sur le moteur intégré sous Linux
({d.s("m2di", "environment/kernel")}), avec une seule exécution partagée entre les deux niveaux
{d.n("m2di", "levels/0/ny")} et {d.n("m2di", "levels/1/ny")} ({d.n("m2di", "repeat")} essai par niveau).
L'environnement demande quatre tâches (<code>CATORY_THREADS</code> =
{d.n("m2di", "environment/requested_thread_environment/CATORY_THREADS")}, <code>BLOOD_THREADS</code> =
{d.n("m2di", "environment/requested_thread_environment/BLOOD_THREADS")}) ; le rapport n'enregistre pas
les tâches réellement actives. Les sources <code>workspace.blood</code>, <code>fem/*.blood</code> et
<code>plane/src/*.blood</code> portent l'empreinte historique mesurée avant la correction d'itéré <code>AT2</code>
spectral ; cette mesure n'a pas été rejouée depuis. La charge moyenne sur
une minute vaut {d.n("m2di", "load_average_before_after/0/0", "f1")} avant l'essai et
{d.n("m2di", "load_average_before_after/1/0", "f1")} après.</p>""")
    out.append(table("Flexion pure 2D, moteur intégré sous Linux, quatre tâches demandées, un essai partagé",
                     ["ny", "DDL libres", "itérations", "total (s)", "CPU (s)", "pic RSS (Mio)",
                      "résidu vrai", "L² u relative", "L² contrainte relative", "énergie / exacte"],
                     integrated_rows, d.ref("m2di")))
    out.append(f"""<p>Le contrôle réussit sans échec. Les ordres observés valent
{d.n("m2di", "levels/1/order_u", "f2")} en déplacement,
{d.n("m2di", "levels/1/order_u_strain_part", "f2")} pour la part de déformation et
{d.n("m2di", "levels/1/order_stress", "f2")} en contrainte. Les itérations, le résidu, les erreurs
L², l'énergie et les ordres coïncident exactement avec la mesure historique à huit tâches demandées
avant la fusion ; seuls les temps, la mémoire et l'écart de réaction rapportée diffèrent. Ce n'est
pas une étude d'accélération : un seul essai a été fait sur le moteur intégré, à une seule demande
de tâches, sur une machine partagée, et l'essai historique à huit tâches précède la fusion avec le
solveur direct. Aucune accélération n'en est extrapolée.</p>
<h3>PCG sans matrice isolé, paliers séquentiels</h3>
<p>Un second banc, distinct du moteur <code>plane</code> intégré, mesure un prototype PCG sans matrice
(stencil) dans <code>perf/phase5/scale/</code> {d.ref("scale_note")}. Ses quatre essais sont
séquentiels, à un fil Blood demandé, et portent sur la même flexion pure T3 avec sortie compacte et
cinq témoins analytiques, sans oracle nodal complet. Ils réussissent tous leurs contrôles internes,
avec les seuils d'arrêt inchangés ; chaque palier est un essai unique sur machine partagée. Pour le
palier <code>ny=1024</code>, l'essai provient d'une copie isolée de l'archive <code>feb14e1</code>
sans historique Git, et aucune répétition ne prouve le déterminisme au-delà du contrôle interne de
sortie enregistré.</p>
{table("PCG sans matrice isolé, un essai séquentiel par palier, machine partagée",
       ["ny", "DDL libres", "itérations", "total (s)", "CPU (s)", "pic RSS (Mio)",
        "résidu vrai", "écart témoin max.", "fils Blood"],
       isolated_rows, d.ref("ny384") + d.ref("ny512") + d.ref("ny768") + d.ref("ny1024") + d.ref("scale_note"))}
<p>Le palier <code>ny=1024</code> compte {d.n("ny1024", "case/dofs")} DDL au total, dont
{d.n("ny1024", "case/free_dofs")} libres, et atteint ce calcul en
{d.n("ny1024", "samples/0/wall_s", "f2")}&nbsp;s, avec {d.n("ny1024", "samples/0/peak_rss_MiB", "f1")}&nbsp;Mio
de pic RSS, {d.n("ny1024", "samples/0/iterations")} itérations et un résidu vrai de
{d.n("ny1024", "samples/0/true_relative_residual", "s3")}. Le contrôle interne et les seuils de
résidu passent, mais la porte de montée en charge conclut
{d.s("pause", "decision")} {d.ref("pause")} : les réactions normalisées sont hors bande, les
itérations dépassent le seuil et une passe non améliorante déclenche la règle de stagnation.</p>
<h4>Décision de PAUSE avant dix millions de DDL</h4>
<p>La porte <code>perf/phase5/scale/pause_gate.py</code> compare l'essai <code>ny=1024</code> à la
référence <code>ny=768</code> sans relancer de solveur. Elle retient trois motifs : la stagnation
d'une passe non améliorante, plus de {d.n("pause", "criteria/iterations/pause_above")} itérations
({d.n("pause", "criteria/iterations/value")} mesurées) et des réactions normalisées hors de la bande
de ±{d.n("pause", "criteria/reactions/band", "f0", "pct")}&nbsp;% par rapport à <code>ny=768</code>.
Le résidu vrai de {d.n("ny1024", "samples/0/true_relative_residual", "s3")} et son excès de
{d.n("pause", "criteria/residual/excess_over_recursive", "s3")} restent sous les seuils, de même que
le temps et la mémoire. Les critères initiaux suffisaient déjà à imposer PAUSE sur les itérations et
les réactions ; la règle de stagnation par passe non améliorante a été ajoutée entre l'archive
<code>feb14e1</code> et le rapport de décision. Les réactions exactes étant nulles, l'origine exacte
de ces valeurs proches de zéro n'est pas établie ; ces rapports ne déduisent aucune dégradation
physique. La porte n'autorise jamais automatiquement un passage à dix millions de DDL :
{d.s("pause", "note")} Aucun calcul à dix millions de DDL n'est lancé et la montée reste suspendue.</p>
<h3>Prototype PCG parallèle plafonné</h3>
<p>Le dossier <code>perf/phase5/parallel/</code> {d.ref("par_note")} contient une variante
parallèle du même prototype stencil sans matrice, distincte du moteur <code>plane</code> intégré.
Le plafond est passé à <code>ny=512</code>. Les campagnes parallèles complètes s’arrêtent à <code>ny=256</code>.
Avec ce nouveau plafond, un essai de régression à <code>ny=128</code> a reproduit les empreintes
des sorties archivées. Cet essai unique ne démontre pas la répétabilité.
La campagne historique <code>ny128</code> répète trois tours par
configuration ; la campagne <code>ny256</code> fait un seul essai par configuration, dans l'ordre
référence séquentielle puis un, deux, quatre, huit et seize fils. Les deux séries tournent sur la
même machine partagée à huit cœurs physiques et seize processeurs logiques, avec les mêmes seuils de
résidu et un résidu vrai recalculé par différences de déplacements T3 avec compensation de
Neumaier. Les commandes de reprise supposent les compilations préalables décrites dans les guides
<code>perf/phase5/scale/README.md</code> et <code>perf/phase5/parallel/README.md</code>.</p>
{table(f"Prototype parallèle {d.n('par128', 'case/ny')}, trois tours par configuration, machine partagée",
       ["tâches demandées", "tâches réelles max", "résolution médiane (s)", "accélération",
        "pic RSS (Mio)", "itérations", "résidu vrai"],
       parallel128_rows, d.ref("par128") + d.ref("par_note"))}
<p>À {d.n("par128", "case/ny")}, l'accélération médiane à seize fils vaut
{d.n("par128", "configs/t1/timing/solve_ns/median", "f2", "ratio", "configs/t16/timing/solve_ns/median")}
par rapport au chemin à un fil ; à deux fils, la médiane est plus lente que le chemin séquentiel.
Les sorties sont reproductibles bit à bit par configuration, et les configurations de deux à seize
fils partagent une même empreinte de sortie, légèrement différente de celle du chemin à un fil, qui
reproduit numériquement la référence séquentielle épinglée.</p>
{table(f"Prototype parallèle {d.n('par256', 'case/ny')}, un essai par configuration, machine partagée",
       ["tâches demandées", "tâches réelles max", "résolution (s)", "accélération",
        "pic RSS (Mio)", "itérations", "résidu vrai"],
       parallel256_rows, d.ref("par256") + d.ref("par_note"))}
<p>À {d.n("par256", "case/ny")}, l'unique essai par configuration donne une accélération de
{d.n("par256", "configs/t1/timing/solve_ns/median", "f2", "ratio", "configs/t16/timing/solve_ns/median")}
à seize fils sur le temps de résolution, avec un écart témoin maximal de
{d.n("par256", "configs/t16/worst_gaps_vs_reference/witness_relative", "s2")} par rapport à la
référence ; les autres écarts restent sous les tolérances du rapport. L'empreinte de sortie est
unique pour les configurations de deux à seize fils, et le chemin à un fil reproduit exactement la
référence.</p>
<p>À <code>ny={d.n("par512", "case/ny")}</code>, la campagne {d.ref("par512")} s’est arrêtée
à deux fils. Le résidu relatif vrai de {d.n("par512", "configs/t2/true_relative_residual", "s3")}
respecte le critère du solveur. Parmi les cinq témoins, seul le déplacement en bas à gauche
(<code>left_bottom</code>) dépasse la tolérance de comparaison avec la référence.
Son écart relatif vaut {d.n("par512", "configs/t2/samples_detail/0/comparison_to_reference/witness_gaps/left_bottom", "s3")}
pour une limite de {d.n("par512", "case/tol_witness", "s2")}. La cause reste indéterminée.
Les essais à quatre, huit et seize fils n’ont pas eu lieu. Cet essai partiel ne démontre
ni répétabilité ni accélération.</p>
<h3>Trois séries distinctes, sans extrapolation</h3>
<p>Les essais uniques monofil du prototype <code>scale</code> (<code>ny=384</code> à
<code>ny=1024</code>), les campagnes du prototype parallèle (<code>ny=128</code> et
<code>ny=256</code>) et les mesures du moteur <code>plane</code> intégré ne sont pas comparables
terme à terme : solveurs et codes différents (stencil sans matrice contre assemblage creux),
nombre de fils, critères d'arrêt, sorties, mémoire et charge machine distincts. Les essais
<code>scale</code> sont uniques et séquentiels ; les campagnes parallèles complètes ne dépassent pas
<code>ny=256</code> ; depuis la fusion, le moteur intégré a fait l’objet d’un seul essai partagé par niveau, avec
la demande de quatre tâches. Les gains affichés pour le prototype parallèle sont internes à sa
série, avec le même binaire sur la même machine partagée. Ces séries ne démontrent donc aucune accélération entre
elles, ni loi d'échelle, ni extrapolation à dix millions de DDL.</p>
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
publique des écarts est utilisée ici : la commande <code>verify</code> compare Catory aux sorties Cast3M
fournies par le lecteur (non publiées) sans écrire <code>comparisons/cast3m_results.json</code> ; seule
la sous-commande <code>compare</code> réécrit ce fichier.</p>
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
            claim(d.get(key, "environment/solver_sources_sha256")
                  == HISTORICAL_PLANE_SOURCES_SHA256,
                  "l'empreinte des sources LE1 correspond aux sources mesurées historiques plane et fem")
            le1_binary = d.get(key, "environment/solver_binary_sha256")
            claim(isinstance(le1_binary, str) and re.fullmatch("[0-9a-f]{64}", le1_binary)
                  and le1_binary != "0" * 64, "empreinte binaire LE1 valide")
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


def check_notched_beam(d):
    raw = d.data("refine")
    claim(isinstance(raw, dict) and raw.get("specimen") == "Ep121"
          and raw.get("simulated_aggregates_only") is True,
          "le rapport Ep121 ne contient que des agrégats simulés")
    protocol = raw["protocol"]
    cases = raw["cases"]
    claim(set(cases) == {"baseline", "refined-0.01"},
          "les deux grilles Ep121 sont présentes")
    base, refined = cases["baseline"], cases["refined-0.01"]
    claim(protocol["specimen"] == "Ep121" and protocol["solver"] == "direct"
          and protocol["unilateral"] is True and protocol["align_pad"] is True
          and protocol["baseline_steps"] == base["n_steps"] == 20
          and len(base["fractions"]) == 20,
          "le protocole Ep121 fige vingt pas directs unilatéraux alignés")
    claim(refined["n_steps"] == len(refined["fractions"]) == 28
          and set(base["fractions"]) <= set(refined["fractions"])
          and set(refined["fractions"]) - set(base["fractions"])
          == {.91, .92, .93, .94, .96, .97, .98, .99}
          and refined["fractions"] == sorted(refined["fractions"]),
          "la grille raffinée ajoute les fractions de la zone de chute")
    for name, case in (("baseline", base), ("refined", refined)):
        peak, final = case["peak"], case["final"]
        claim(peak["at_boundary"] is False and 0 < peak["force_N"]
              and 0 < final["force_N"] < peak["force_N"],
              f"{name} : pic intérieur supérieur à la force finale")
        gap = final["work_gap_J"]
        stored = final["elastic_J"] + final["fracture_J"]
        claim(math.isclose(gap, final["work_trapezoid_J"] - stored, rel_tol=1e-12, abs_tol=1e-15),
              f"{name} : écart signé travail moins énergies")
        claim(math.isclose(final["gap_rel_stored"], gap / stored, rel_tol=1e-12, abs_tol=0.0),
              f"{name} : écart final rapporté à l'énergie stockée")
        claim(math.isclose(final["gap_rel_work"], gap / final["work_trapezoid_J"],
                           rel_tol=1e-12, abs_tol=0.0),
              f"{name} : écart final rapporté au travail trapézoïdal")
        claim(final["gap_rel_stored"] > 0 and final["gap_rel_work"] > 0,
              f"{name} : l'écart énergétique final reste ouvert")
        checkpoints = case["checkpoints"]
        claim(math.isclose(checkpoints["1"]["force_N"], final["force_N"], rel_tol=0, abs_tol=1e-12)
              and math.isclose(checkpoints["1"]["work_gap_J"], gap, rel_tol=0, abs_tol=1e-15),
              f"{name} : le point final coïncide avec le point de contrôle 1")
        drops = case["force_drops"]
        jump = case["jump"]
        claim(jump["before_fraction"] >= peak["fraction"]
              and jump["after_fraction"] > jump["before_fraction"],
              f"{name} : la chute suit le pic")
        claim(math.isclose(jump["drop_N"], jump["before_force_N"] - jump["after_force_N"],
                           rel_tol=1e-12, abs_tol=1e-12)
              and math.isclose(jump["relative_drop"], jump["drop_N"] / jump["before_force_N"],
                               rel_tol=1e-12, abs_tol=0.0),
              f"{name} : chute principale cohérente")
        for index, drop in enumerate(drops):
            claim(math.isclose(drop["drop_N"],
                               drop["before_force_N"] - drop["after_force_N"],
                               rel_tol=1e-12, abs_tol=1e-12)
                  and math.isclose(drop["relative_drop"],
                                   drop["drop_N"] / drop["before_force_N"],
                                   rel_tol=1e-12, abs_tol=0.0),
                  f"{name} : chute {index} cohérente")
        energy = case["energy"]
        residual = case["residuals"]
        claim(0 <= residual["max_mechanical_residual"] <= 1e-10
              and 0 <= residual["max_damage_residual"] <= 1e-9
              and residual["max_abs_force_imbalance_N"] >= 0
              and residual["max_tensile_pad_N"] == 0,
              f"{name} : résidus sous les seuils et aucune traction du plateau")
        claim(case["irreversibility"]["damage_non_decreasing"] is True
              and case["irreversibility"]["damage_decrease_count"] == 0
              and case["irreversibility"]["max_damage_decrease"] == 0,
              f"{name} : dommage irréversible")
        claim(energy["max_fracture_recomputation_discrepancy_J"] >= 0
              and energy["max_work_trapezoid_discrepancy_J"] >= 0
              and energy["max_signed_gap_recomputation_discrepancy_J"] >= 0,
              f"{name} : réintégrations énergétiques cohérentes")
    claim(base["jump"]["before_fraction"] == base["peak"]["fraction"] == 0.9
          and base["jump"]["after_fraction"] == 0.95,
          "la chute principale du pas à pas se situe entre 0,90 et 0,95")
    claim(refined["jump"]["before_fraction"] == 0.92
          and refined["jump"]["after_fraction"] == 0.93
          and len(refined["force_drops"]) == 3
          and refined["force_drops"][1]["before_fraction"] == 0.95
          and refined["force_drops"][1]["after_fraction"] == 0.96
          and refined["force_drops"][1]["drop_N"] > 0,
          "la grille raffinée localise la chute principale et révèle la seconde chute")
    comparison = raw["comparisons_vs_baseline"]["refined-0.01"]
    peak_cmp = comparison["peak"]
    claim(math.isclose(peak_cmp["force_difference_N"],
                       refined["peak"]["force_N"] - base["peak"]["force_N"],
                       rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(peak_cmp["force_relative"],
                           peak_cmp["force_difference_N"] / base["peak"]["force_N"],
                           rel_tol=1e-12, abs_tol=0.0),
          "le changement de pic est recalculé par rapport au pas à pas")
    final_cmp = comparison["final"]
    baseline_gap = base["final"]["work_gap_J"]
    refined_gap = refined["final"]["work_gap_J"]
    final_gap_difference = refined_gap - baseline_gap
    claim(math.isclose(final_cmp["work_gap_difference_J"], final_gap_difference,
                       rel_tol=1e-12, abs_tol=1e-15),
          "la différence de gap final correspond aux deux bilans")
    claim(math.isclose(comparison["common_fractions"]["0.95"]["work_gap_J"],
                       refined["checkpoints"]["0.95"]["work_gap_J"]
                       - base["checkpoints"]["0.95"]["work_gap_J"],
                       rel_tol=1e-12, abs_tol=1e-15)
          and math.isclose(comparison["common_fractions"]["0.95"]["force_N"],
                           refined["checkpoints"]["0.95"]["force_N"]
                           - base["checkpoints"]["0.95"]["force_N"],
                           rel_tol=1e-12, abs_tol=1e-12),
          "les écarts au point commun 0,95 sont recalculés")
    interval = comparison["common_intervals"]["interval_0_95_to_1_00"]
    base_increment = baseline_gap - base["checkpoints"]["0.95"]["work_gap_J"]
    refined_increment = refined_gap - refined["checkpoints"]["0.95"]["work_gap_J"]
    claim(math.isclose(interval["baseline_gap_increment_J"], base_increment,
                       rel_tol=1e-12, abs_tol=1e-15)
          and math.isclose(interval["case_gap_increment_J"], refined_increment,
                           rel_tol=1e-12, abs_tol=1e-15)
          and math.isclose(interval["increment_difference_case_minus_baseline_J"],
                           refined_increment - base_increment,
                           rel_tol=1e-12, abs_tol=1e-15)
          and math.isclose(interval["final_gap_difference_case_minus_baseline_J"],
                           final_gap_difference, rel_tol=1e-12, abs_tol=1e-15)
          and math.isclose(interval["share_of_final_gap_difference"],
                           (refined_increment - base_increment) / final_gap_difference,
                           rel_tol=1e-12, abs_tol=0.0),
          "la part du dernier intervalle commun est recalculée")
    after = comparison["common_intervals"]["after_main_jump"]
    claim(math.isclose(base["energy"]["max_gap_rel_stored"],
                       base["final"]["gap_rel_stored"], rel_tol=1e-12, abs_tol=0.0)
          and base["energy"]["max_gap_rel_stored_fraction"] == 1.0
          and math.isclose(base["energy"]["max_gap_rel_work"],
                           base["final"]["gap_rel_work"], rel_tol=1e-12, abs_tol=0.0)
          and base["energy"]["max_gap_rel_work_fraction"] == 1.0,
          "le maximum énergétique du pas à pas est atteint au point final")
    claim(math.isclose(refined["energy"]["max_gap_rel_stored"],
                       after["case"]["gap_rel_stored"], rel_tol=1e-12, abs_tol=0.0)
          and refined["energy"]["max_gap_rel_stored_fraction"] == 0.93
          and math.isclose(refined["energy"]["max_gap_rel_work"],
                           after["case"]["gap_rel_work"], rel_tol=1e-12, abs_tol=0.0)
          and refined["energy"]["max_gap_rel_work_fraction"] == 0.93
          and math.isclose(after["max_gap_rel_stored_baseline"],
                           base["energy"]["max_gap_rel_stored"], rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(after["max_gap_rel_work_baseline"],
                           base["energy"]["max_gap_rel_work"], rel_tol=1e-12, abs_tol=0.0),
          "le maximum raffiné est atteint juste après la chute principale")
    claim(refined["energy"]["max_gap_rel_stored"] > base["energy"]["max_gap_rel_stored"]
          and refined["final"]["gap_rel_stored"] < base["final"]["gap_rel_stored"],
          "le maximum relatif et l'écart final évoluent distinctement")
    claim(refined["peak"]["force_N"] > base["peak"]["force_N"]
          and comparison["peak"]["force_relative"] < 0.001
          and refined["jump"]["drop_N"] < base["jump"]["drop_N"],
          "le raffinement déplace peu le pic et la chute principale")
    limitations = raw["limitations"]
    claim(isinstance(limitations, list) and len(limitations) == 3
          and any("not a mesh convergence study" in item for item in limitations)
          and any("No convergence threshold" in item for item in limitations)
          and any("remain outside the repository" in item for item in limitations),
          "le rapport refuse convergence et données brutes")


def spatial_study(d):
    key = "spatial"
    raw = d.data(key)
    claim(isinstance(raw, dict) and raw.get("specimen") == "Ep121"
          and raw.get("simulated_aggregates_only") is True
          and raw.get("refinement_axis") == "spatial_mesh_h",
          "le rapport spatial Ep121 est reconnu")
    protocol = raw.get("protocol")
    claim(isinstance(protocol, dict) and protocol.get("solver") == "direct"
          and protocol.get("unilateral") is True and protocol.get("align_pad") is True
          and protocol.get("steps") == 20 and len(protocol.get("fractions") or []) == 20
          and protocol.get("reference_commit", "").startswith("ba421d3"),
          "le protocole spatial fixe les paramètres et le binaire historique pré-J2")
    cases = raw.get("cases")
    expected = {"h-0.020": 0.02, "h-0.015": 0.015, "h-0.0125": 0.0125, "baseline": 0.01}
    claim(isinstance(cases, dict) and set(cases) == set(expected),
          "les quatre niveaux spatiaux retenus sont présents")
    for name, h_m in expected.items():
        c = cases[name]
        claim(isinstance(c, dict) and math.isclose(c.get("h_m", -1), h_m, abs_tol=1e-12)
              and c.get("n_steps") == 20 and c.get("fractions") == protocol["fractions"],
              f"niveau spatial {name} : maille et fractions figées")
        peak, final, acc = c["peak"], c["final"], c["acceptance"]
        stored = final["elastic_J"] + final["fracture_J"]
        claim(math.isclose(final["work_gap_J"],
                           final["work_trapezoid_J"] - stored, rel_tol=1e-12, abs_tol=1e-15),
              f"niveau spatial {name} : écart travail moins énergies")
        claim(math.isclose(final["gap_rel_stored"], final["work_gap_J"] / stored,
                           rel_tol=1e-12, abs_tol=0.0)
              and math.isclose(final["gap_rel_work"], final["work_gap_J"]
                               / final["work_trapezoid_J"], rel_tol=1e-12, abs_tol=0.0),
              f"niveau spatial {name} : écarts relatifs cohérents")
        claim(math.isclose(acc["max_gap_rel_stored_before_or_at_peak"],
                           abs(acc["max_gap_rel_stored_before_or_at_peak_signed"]),
                           rel_tol=1e-12, abs_tol=0.0)
              and acc["prepeak_gap_within_0_1pct"]
              is (acc["max_gap_rel_stored_before_or_at_peak"] <= 0.001),
              f"niveau spatial {name} : critère avant pic cohérent")
        claim(acc["global_gap_within_5pct"]
              is (acc["max_gap_rel_stored_over_path"] <= 0.05),
              f"niveau spatial {name} : critère global cohérent")
    base = cases["baseline"]
    claim(base["peak"]["at_boundary"] is False
          and base["acceptance"]["global_gap_within_5pct"] is True
          and base["acceptance"]["prepeak_gap_within_0_1pct"] is True
          and math.isclose(base["acceptance"]["max_gap_rel_stored_over_path"],
                           base["final"]["gap_rel_stored"], rel_tol=1e-12, abs_tol=0.0),
          "le niveau de référence h = 10 mm reste sous le critère global")
    coarse = cases["h-0.020"]
    claim(coarse["peak"]["at_boundary"] is True
          and coarse["peak"]["fraction"] == 1.0 and coarse["final"]["fraction"] == 1.0
          and math.isclose(coarse["peak"]["force_N"], coarse["final"]["force_N"],
                           rel_tol=1e-12, abs_tol=0.0)
          and coarse["acceptance"]["global_gap_within_5pct"] is True,
          "au niveau h = 20 mm le pic échantillonné à la borne finale est une borne inférieure")
    fine = cases["h-0.015"]
    claim(fine["peak"]["at_boundary"] is False
          and fine["acceptance"]["global_gap_within_5pct"] is False
          and fine["acceptance"]["max_gap_rel_stored_over_path"] > 0.05
          and fine["acceptance"]["prepeak_gap_within_0_1pct"] is True,
          "au niveau h = 15 mm l'écart global dépasse cinq pour cent")
    mid = cases["h-0.0125"]
    claim(mid["peak"]["at_boundary"] is False
          and mid["acceptance"]["global_gap_within_5pct"] is False
          and mid["acceptance"]["max_gap_rel_stored_over_path"] > 0.05
          and mid["acceptance"]["max_gap_rel_stored_fraction"] == 0.95
          and mid["final"]["gap_rel_stored"] < mid["acceptance"]["max_gap_rel_stored_over_path"]
          and mid["acceptance"]["prepeak_gap_within_0_1pct"] is True,
          "au niveau h = 12,5 mm le maximum énergétique dépasse cinq pour cent près de la chute")
    comparisons = raw.get("comparisons_vs_baseline")
    claim(isinstance(comparisons, dict) and set(comparisons) == {"h-0.020", "h-0.015", "h-0.0125"},
          "les comparaisons au niveau de référence sont présentes")
    for name in ("h-0.020", "h-0.015", "h-0.0125"):
        comp = comparisons[name]
        claim(math.isclose(comp["peak"]["force_difference_N"],
                           cases[name]["peak"]["force_N"] - base["peak"]["force_N"],
                           rel_tol=1e-12, abs_tol=1e-12)
              and math.isclose(comp["final"]["force_difference_N"],
                               cases[name]["final"]["force_N"] - base["final"]["force_N"],
                               rel_tol=1e-12, abs_tol=1e-12),
              f"comparaison spatiale {name} : écarts de force recalculés")
    limitations = raw.get("limitations")
    claim(isinstance(limitations, list) and len(limitations) == 10
          and any("Only the mesh size h changes" in item for item in limitations)
          and any("not nested" in item for item in limitations)
          and any("At h = 20 mm" in item for item in limitations)
          and any("No convergence order" in item for item in limitations)
          and any("recomputed fracture/elastic energies" in item for item in limitations),
          "le rapport spatial refuse convergence et maille emboîtée")
    note = d.text("spatial_note")
    claim("`h = 8 mm`" in note and "failed at fraction 0.95" in note
          and "no partial history was accepted" in note
          and "failed at fraction 1.0" in note and "empty stdout" in note
          and "Fifth level from a separate direct run" in note
          and "both refusals above remain unchanged" in note
          and "solver changed between runs" in note
          and "sharp drop between 0.90 and 0.95 unresolved" in note
          and "no repeatability estimate" in note
          and "spatial convergence nor experimental validation" in note
          and "1,500 s" in note and "2,433 s" in note,
          "le niveau h = 8 mm reste distinct, les refus 0,95 et 1,0 sont conservés")
    h8_key = "spatial_h8"
    h8 = d.data(h8_key)
    historical_binary = protocol.get("historical_binary_sha256")
    refused_input = "3dadf50680c8972ae4ad76986d9dc1ba19e7b2b11d17b03e240509e456c90f72"
    refused_solver = "3adcf1221ebda0c89158cede1a4fadbd8f7d624cc4492b18645e98e151bbb6ab"
    claim(re.fullmatch(r"[0-9a-f]{64}", historical_binary or "") is not None
          and historical_binary != "0" * 64,
          "l'empreinte du binaire historique pré-J2 est valide")
    claim(isinstance(h8, dict) and h8.get("level") == "h-0.008"
          and h8.get("solver") == "plane --direct",
          "le cinquième niveau spatial h = 8 mm est un essai direct distinct")
    claim(refused_input in note and refused_solver in note
          and h8.get("input_sha256") == refused_input,
          "l'essai h = 8 mm reprend l'entrée du refus à pleine charge")
    h8_solver = h8.get("solver_sha256")
    claim(isinstance(h8_solver, str)
          and re.fullmatch(r"[0-9a-f]{64}", h8_solver) is not None
          and h8_solver != "0" * 64
          and h8_solver != historical_binary and h8_solver != refused_solver,
          "le binaire du cinquième niveau diffère du binaire historique et de celui du refus")
    claim(h8.get("timeout_s") == 86400
          and h8.get("virtual_memory_limit_KiB") == 4194304
          and h8.get("wall_s") > 1500.0 and h8.get("wall_s") < h8["timeout_s"],
          "l'essai h = 8 mm dépasse le délai standard sans atteindre son délai élargi")
    claim(h8.get("fractions_exact_frozen_grid") is True
          and h8.get("fractions") == protocol["fractions"]
          and h8.get("final_travel_m") == protocol["final_travel_m"],
          "le cinquième niveau reprend la grille de vingt fractions et la course finale")
    claim(h8.get("model_roundtrip_exact") is True
          and h8.get("strict_at2_parser_and_final_balance") == "PASS"
          and h8.get("mesh_refinement_validate_case") == "PASS",
          "le cinquième niveau passe le parseur strict et la validation de cas")
    claim(h8.get("irreversible_node_by_node") is True
          and h8.get("max_negative_damage_change") == 0.0
          and h8.get("max_tensile_pad_N") == 0.0
          and h8.get("min_pad_gap_m") == 0.0
          and h8.get("max_damage") == 1.0
          and h8.get("final_damage_max") == 1.0,
          "le niveau h = 8 mm respecte l'irréversibilité et le contact unilatéral")
    steps = h8.get("per_step")
    claim(isinstance(steps, list) and len(steps) == len(protocol["fractions"]),
          "l'historique h = 8 mm contient vingt pas")
    work = previous_force = previous_damage = 0.0
    gaps, work_gaps = [], []
    for index, (row, fraction) in enumerate(zip(steps, protocol["fractions"]), 1):
        claim(row.get("step") == index
              and math.isclose(row.get("fraction", -1), fraction, abs_tol=1e-12),
              f"pas {index} du niveau h = 8 mm : fraction attendue")
        force = row["force_N"]
        work += (previous_force + force) * h8["final_travel_m"] / (2 * len(steps))
        stored = row["elastic_J"] + row["fracture_J"]
        claim(math.isclose(work, row["work_trapezoid_J"], rel_tol=1e-12, abs_tol=1e-13)
              and math.isclose(work - stored, row["work_gap_J"], rel_tol=1e-12, abs_tol=1e-13)
              and math.isclose(row["gap_rel_stored"], row["work_gap_J"] / stored,
                               rel_tol=1e-12, abs_tol=1e-15),
              f"pas {index} du niveau h = 8 mm : travail et écart énergétique cohérents")
        claim(row["mechanical_residual"] <= h8["mechanical_tolerance"]
              and row["damage_residual"] <= h8["damage_tolerance"]
              and row["max_damage"] >= previous_damage,
              f"pas {index} du niveau h = 8 mm : résidus et irréversibilité")
        gaps.append(row["gap_rel_stored"])
        work_gaps.append(row["work_gap_J"] / row["work_trapezoid_J"])
        previous_force, previous_damage = force, row["max_damage"]
    claim(math.isclose(h8["max_mechanical_residual"],
                       max(row["mechanical_residual"] for row in steps),
                       rel_tol=1e-12, abs_tol=1e-18)
          and math.isclose(h8["max_damage_residual"],
                           max(row["damage_residual"] for row in steps),
                           rel_tol=1e-12, abs_tol=1e-18)
          and h8["max_mechanical_residual"] <= h8["mechanical_tolerance"]
          and h8["max_damage_residual"] <= h8["damage_tolerance"],
          "les résidus maximaux du niveau h = 8 mm sont cohérents et sous les seuils")
    peak_index = max(range(len(steps)), key=lambda i: steps[i]["force_N"])
    peak_row, peak = steps[peak_index], h8["peak"]
    claim(peak_row["step"] == peak["sample"]
          and math.isclose(peak["fraction"], peak_row["fraction"], abs_tol=1e-12)
          and math.isclose(peak["force_N"], peak_row["force_N"], rel_tol=1e-12)
          and math.isclose(peak["cmod_m"], peak_row["cmod_m"], rel_tol=1e-12)
          and math.isclose(peak["travel_m"], h8["final_travel_m"] * peak["fraction"],
                           rel_tol=1e-12)
          and math.isclose(peak["max_damage"], peak_row["max_damage"], rel_tol=1e-12)
          and math.isclose(peak["crown_damage"], peak_row["max_damage"], rel_tol=1e-12)
          and peak["at_boundary"] is False,
          "le pic échantillonné du niveau h = 8 mm correspond au pas 18, hors borne")
    final, last = h8["final"], steps[-1]
    final_stored = final["elastic_J"] + final["fracture_J"]
    claim(final["fraction"] == last["fraction"] == protocol["fractions"][-1]
          and math.isclose(final["force_N"], last["force_N"], rel_tol=1e-12)
          and math.isclose(final["cmod_m"], last["cmod_m"], rel_tol=1e-12)
          and math.isclose(final["elastic_J"], last["elastic_J"], rel_tol=1e-12)
          and math.isclose(final["fracture_J"], last["fracture_J"], rel_tol=1e-12)
          and math.isclose(final["work_trapezoid_J"], last["work_trapezoid_J"], rel_tol=1e-12)
          and math.isclose(final["work_gap_J"], last["work_gap_J"], rel_tol=1e-12)
          and math.isclose(final["gap_rel_stored"], last["gap_rel_stored"], rel_tol=1e-12)
          and math.isclose(final["work_gap_J"],
                           final["work_trapezoid_J"] - final_stored,
                           rel_tol=1e-12, abs_tol=1e-15)
          and final["work_gap_J"] > 0
          and math.isclose(final["gap_rel_stored"], final["work_gap_J"] / final_stored,
                           rel_tol=1e-12, abs_tol=1e-15)
          and math.isclose(final["gap_rel_work"],
                           final["work_gap_J"] / final["work_trapezoid_J"],
                           rel_tol=1e-12, abs_tol=1e-15)
          and final["max_damage"] == last["max_damage"] == h8["final_damage_max"],
          "le point final du niveau h = 8 mm est cohérent avec le dernier pas")
    acc = h8["acceptance"]
    gap_index = max(range(len(gaps)), key=lambda i: abs(gaps[i]))
    peak_fraction = peak["fraction"]
    prepeak_index = max((i for i, row in enumerate(steps)
                         if row["fraction"] <= peak_fraction),
                        key=lambda i: abs(gaps[i]))
    claim(acc["peak_at_boundary"] is False
          and math.isclose(acc["max_gap_rel_stored_over_path"], abs(gaps[gap_index]),
                           rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(acc["max_gap_rel_stored_signed_at_max"], gaps[gap_index],
                           rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(acc["max_gap_rel_stored_fraction"],
                           steps[gap_index]["fraction"], rel_tol=1e-12, abs_tol=0.0)
          and acc["max_gap_rel_stored_fraction"] == 0.95
          and gaps[gap_index] > 0
          and final["gap_rel_stored"] < acc["max_gap_rel_stored_over_path"]
          and acc["global_gap_within_5pct"]
          is (acc["max_gap_rel_stored_over_path"] <= 0.05)
          and acc["global_gap_within_5pct"] is True,
          "le niveau h = 8 mm atteint son écart maximal à 0,95, sous le critère global")
    claim(math.isclose(acc["max_gap_rel_stored_before_or_at_peak"],
                       abs(gaps[prepeak_index]), rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(acc["max_gap_rel_stored_before_or_at_peak_signed"],
                           gaps[prepeak_index], rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(acc["max_gap_rel_stored_before_or_at_peak_fraction"],
                           steps[prepeak_index]["fraction"], rel_tol=1e-12, abs_tol=0.0)
          and acc["max_gap_rel_stored_before_or_at_peak"] <= 0.001
          and acc["prepeak_gap_within_0_1pct"]
          is (acc["max_gap_rel_stored_before_or_at_peak"] <= 0.001)
          and acc["prepeak_gap_within_0_1pct"] is True,
          "l'écart avant ou au pic échantillonné du niveau h = 8 mm reste sous 0,1 pour cent")
    energy = h8["energy"]
    tol = protocol["coherence_tolerances"]
    work_index = max(range(len(work_gaps)), key=lambda i: abs(work_gaps[i]))
    claim(math.isclose(energy["recomputed_work_trapezoid_J"],
                       final["work_trapezoid_J"], rel_tol=1e-12, abs_tol=1e-15)
          and energy["max_work_trapezoid_discrepancy_J"] <= tol["energy_abs_J"]
          and energy["max_fracture_recomputation_discrepancy_J"] <= tol["energy_abs_J"]
          and energy["max_elastic_half_force_travel_discrepancy_J"] <= tol["elastic_abs_J"]
          and energy["max_signed_gap_recomputation_discrepancy_J"] <= tol["energy_abs_J"]
          and math.isclose(energy["max_gap_rel_stored"],
                           acc["max_gap_rel_stored_over_path"], rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(energy["max_gap_rel_stored_signed"],
                           acc["max_gap_rel_stored_signed_at_max"],
                           rel_tol=1e-12, abs_tol=0.0)
          and energy["max_gap_rel_stored_fraction"] == acc["max_gap_rel_stored_fraction"]
          and math.isclose(energy["max_gap_rel_work"], abs(work_gaps[work_index]),
                           rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(energy["max_gap_rel_work_signed"], work_gaps[work_index],
                           rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(energy["max_gap_rel_work_fraction"],
                           steps[work_index]["fraction"], rel_tol=1e-12, abs_tol=0.0),
          "le bilan énergétique du niveau h = 8 mm est cohérent avec les pas")
    residuals = h8["residuals"]
    claim(residuals["max_mechanical_residual"] == h8["max_mechanical_residual"]
          and residuals["max_damage_residual"] == h8["max_damage_residual"]
          and residuals["max_abs_force_imbalance_N"] == h8["max_abs_force_imbalance_N"]
          and residuals["max_tensile_pad_N"] == h8["max_tensile_pad_N"]
          and residuals["min_pad_gap_m"] == h8["min_pad_gap_m"]
          and residuals["max_abs_force_imbalance_N"] <= tol["force_balance_abs_N"],
          "les résidus et l'équilibre déclarés du niveau h = 8 mm concordent")
    claim(math.isclose(h8["baseline_published_peak_force_N"], base["peak"]["force_N"],
                       rel_tol=1e-12)
          and h8["baseline_published_peak_fraction"] == base["peak"]["fraction"]
          and math.isclose(h8["baseline_published_final_force_N"], base["final"]["force_N"],
                           rel_tol=1e-12)
          and math.isclose(h8["delta_peak_force_N_vs_baseline"],
                           peak["force_N"] - base["peak"]["force_N"],
                           rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(h8["delta_final_force_N_vs_baseline"],
                           final["force_N"] - base["final"]["force_N"],
                           rel_tol=1e-12, abs_tol=1e-12),
          "les écarts du cinquième niveau au niveau h = 10 mm sont recalculés")
    rows = []
    for name in ("h-0.020", "h-0.015", "h-0.0125", "baseline"):
        p = f"cases/{name}/"
        rows.append([
            d.n(key, p + "h_m", "g", "mm"),
            d.n(key, p + "triangles"),
            d.n(key, p + "peak/force_N", "f2"),
            d.n(key, p + "peak/fraction", "f2"),
            d.n(key, p + "final/force_N", "f2"),
            d.n(key, p + "final/gap_rel_stored", "f3", "pct"),
            d.n(key, p + "acceptance/max_gap_rel_stored_over_path", "f3", "pct"),
            d.n(key, p + "acceptance/max_gap_rel_stored_before_or_at_peak", "f3", "pct"),
        ])
    h8_row = [
        d.lit("spatial_note", "h = 8 mm"),
        d.n(h8_key, "peak/force_N", "f2"),
        d.n(h8_key, "peak/fraction", "f2"),
        d.n(h8_key, "peak/cmod_m", "f2", "micro"),
        d.n(h8_key, "final/force_N", "f2"),
        d.n(h8_key, "final/cmod_m", "f2", "micro"),
        d.n(h8_key, "final/gap_rel_stored", "f3", "pct"),
        d.n(h8_key, "acceptance/max_gap_rel_stored_over_path", "f3", "pct"),
        d.n(h8_key, "acceptance/max_gap_rel_stored_before_or_at_peak", "f3", "pct"),
        d.n(h8_key, "wall_s", "f0"),
    ]
    return f"""
<h3>Raffinement spatial du maillage sur le spécimen entaillé</h3>
<p>Une étude distincte fait varier la seule taille maximale d'arête <em>h</em> du maillage du
contrôle direct <code>Ep121</code>, à géométrie, entaille, appuis, plateau unilatéral aligné de
{d.n(key, "protocol/requested_width_m", "g", "mm")}&nbsp;mm, {d.n(key, "protocol/steps")} pas de
chargement, course finale, paramètres <code>AT2</code> spectraux et tolérances figés. Ce n'est pas l'étude de
sensibilité au pas de chargement décrite plus haut sur la maille de référence. Les maillages ne
sont pas emboîtés et la longueur interne reste fixe : le rapport <em>h</em>/ℓ change et la bande
de dommage localisée est résolue différemment. Seuls des agrégats scalaires sont comparés, jamais
les champs nodaux de dommage.</p>
{table("Spécimen entaillé : quatre maillages à paramètres figés, sans conclusion de convergence",
       ["h (mm)", "triangles", "force au pic (N)", "fraction du pic", "force finale (N)",
        "écart final / stockée (%)", "écart max / stockée (%)", "écart max avant pic (%)"],
       rows, d.ref(key))}
<p>À {d.lit("spatial_note", "h = 10 mm")} — maille de référence de cette étude — l'écart
énergétique maximal vaut {d.n(key, "cases/baseline/acceptance/max_gap_rel_stored_over_path", "f3", "pct")}&nbsp;%
de l'énergie stockée, atteint au point final, et l'écart avant ou au pic reste sous
{d.n(key, "cases/baseline/acceptance/max_gap_rel_stored_before_or_at_peak", "f3", "pct")}&nbsp;%.
Au maillage grossier {d.lit("spatial_note", "h = 20 mm")}, le maximum échantillonné se situe à la
borne finale : c'est seulement une borne inférieure du pic, pas un pic intérieur, et le dommage
maximal reste partiel. À {d.lit("spatial_note", "h = 15 mm")} l'écart maximal atteint
{d.n(key, "cases/h-0.015/acceptance/max_gap_rel_stored_over_path", "f3", "pct")}&nbsp;%, et à
{d.lit("spatial_note", "h = 12.5 mm")} il vaut
{d.n(key, "cases/h-0.0125/acceptance/max_gap_rel_stored_over_path", "f3", "pct")}&nbsp;% à la
fraction {d.n(key, "cases/h-0.0125/acceptance/max_gap_rel_stored_fraction", "f2")} ; tous deux
dépassent le critère global de {d.lit("spatial_note", "5%")}, alors que l'écart avant pic
reste sous le critère pré-pic de {d.lit("spatial_note", "0.1%")}. Le niveau
{d.lit("spatial_note", "h = 8 mm")} reste exclu de cette synthèse historique. Le calcul direct
historique a échoué à la {d.lit("spatial_note", "fraction 0.95")} et aucun historique partiel
n'est accepté. Un essai distinct, reparti de zéro avec la recherche par triplets, a franchi ce point
mais Newton a échoué à la {d.lit("spatial_note", "fraction 1.0")}, à pleine charge.
La sortie standard vide ne fournit aucune courbe supplémentaire.</p>
<p>Le calcul à {d.lit("spatial_note", "h = 8 mm")} a ensuite atteint la pleine charge.
Le solveur classe désormais les corrections d'arrondi selon des critères mécaniques.
Ce cinquième niveau reprend les données d'entrée du dernier essai et la même grille de
chargement. La section des constructions indique l'empreinte du nouveau binaire.
Le pic échantillonné vaut
{d.n(h8_key, "peak/force_N", "f2")} N à la fraction {d.n(h8_key, "peak/fraction", "f2")} et pour
une ouverture de {d.n(h8_key, "peak/cmod_m", "f2", "micro")} µm, soit
{d.lit("spatial_note", "1.93%")} sous le pic de la maille de référence. La force finale vaut
{d.n(h8_key, "final/force_N", "f2")} N à {d.n(h8_key, "final/cmod_m", "f2", "micro")} µm.
L'écart énergétique relatif maximal avant ou au pic échantillonné atteint
{d.n(h8_key, "acceptance/max_gap_rel_stored_before_or_at_peak", "f4", "pct")}&nbsp;%
(signé {d.n(h8_key, "acceptance/max_gap_rel_stored_before_or_at_peak_signed", "f4", "pct")}&nbsp;%
à la fraction {d.n(h8_key, "acceptance/max_gap_rel_stored_before_or_at_peak_fraction", "f2")}),
et le maximum global vaut {d.n(h8_key, "acceptance/max_gap_rel_stored_over_path", "f4", "pct")}&nbsp;%
à la fraction {d.n(h8_key, "acceptance/max_gap_rel_stored_fraction", "f2")}. Le travail final
dépasse les énergies élastique et de fracture stockées de {d.lit("spatial_note", "1.754 mJ")},
soit {d.n(h8_key, "final/gap_rel_stored", "f3", "pct")}&nbsp;% de l'énergie stockée.
Les incréments de {d.lit("spatial_note", "5%")} laissent toutefois la chute vive entre
{d.n(h8_key, "peak/fraction", "f2")} et {d.n(h8_key, "acceptance/max_gap_rel_stored_fraction", "f2")}
non résolue. L'essai a duré {d.n(h8_key, "wall_s", "f0")} s, au-delà du délai par calcul de
{d.lit("spatial_note", "1500 s")} qui l'aurait interrompu. Le délai accordé était de
{d.n(h8_key, "timeout_s", "f0")} s. Une seule exécution ne fournit aucune estimation de
répétabilité, et le pic plus bas ne démontre ni convergence spatiale ni validation expérimentale.</p>
{table("Cinquième niveau à huit millimètres, essai direct séparé depuis zéro",
       ["h", "force au pic (N)", "fraction du pic", "CMOD au pic (µm)", "force finale (N)",
        "CMOD finale (µm)", "écart final / stockée (%)", "écart max / stockée (%)",
        "écart max avant pic (%)", "durée (s)"],
       [h8_row], d.ref(h8_key))}
<p>Aucune convergence en maillage, aucune majoration d'erreur, aucun bilan énergétique fermé et aucune validation prédictive ne sont revendiqués.</p>
<p>Cette synthèse spatiale <code>Ep121</code> à quatre niveaux est une mesure historique pré-J2 : elle repose sur le
binaire direct historique sous le commit <code>ba421d3</code>, conservé sans reconstruction ni
nouveau calcul après le correctif de plasticité J2. Le cinquième niveau à huit millimètres est
un essai direct séparé, avec un autre binaire. Les deux études sont distinctes des mesures
linéaires de flexion, LE1, bicouche et thermoélastique, rejouées après ce correctif ;
leurs empreintes figurent dans la section des constructions. Ces quatre mesures conservent
l'empreinte historique des sources <code>plane/src/</code> et <code>fem/</code> antérieure
à la correction d'itéré <code>AT2</code> spectral, sans rejeu depuis ; les mesures bicouche et
thermoélastique conservent aussi l'empreinte des sources thermiques de la publication
quarante, <code>thermal/src/</code> ayant ensuite évolué pour la performance en publications
quarante-quatre et quarante-cinq (stages un à trois et PCG multithread), sans rejeu de ces
deux mesures. Aucune de ces reprises ne réactualise les historiques <code>Ep121</code>.
La commande <code>summarize</code> requiert les quatre historiques bruts <code>WORK/*.json</code>
de la synthèse historique ; le cinquième niveau est publié séparément dans
<code>python/studies/notched_beam/mesh_refinement/h8_direct.json</code>. Ces fichiers bruts ne sont
pas publiés. Le protocole de maillage décrit comment les générer avant de recalculer la synthèse.</p>"""


def _is_sha256(value):
    return (isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None
            and value != "0" * 64)


def check_uncertainty(d):
    raw = d.data("uncertainty")
    claim(isinstance(raw, dict)
          and raw.get("schema") == "catory-notched-beam-uncertainty-confrontation-2"
          and raw.get("study") == "python/studies/notched_beam/uncertainty"
          and raw.get("measurement_status")
          == "offline_aggregate_recomputed_from_preserved_outputs"
          and raw.get("non_blind") is True
          and raw.get("specimen_roles") == {
              "Ep134": "calibration only; excluded from control conclusions",
              "Ep235": "same-size control with frozen parameters",
              "Ep121": "size-transfer control with frozen parameters"},
          "la confrontation hors ligne, ses rôles et son caractère non aveugle sont reconnus")
    claim("inspected before" in raw.get("non_blind_reason", "")
          and "non-blind" in raw.get("non_blind_reason", ""),
          "les rôles non aveugles restent déclarés")
    crit = raw["criteria"]
    cdm = crit["common_domain_metrics"]
    claim(cdm.get("grid_points") == 101 and cdm.get("extrapolation") is False
          and cdm.get("residual_definition") == "simulated minus experimental force_N"
          and cdm.get("aggregation") == ["bias_N", "rms_N", "maximum_absolute_residual_N"]
          and "intersection" in cdm.get("domain", ""),
          "les erreurs portent sur 101 points communs interpolés sans extrapolation")
    peak_rule = crit["peak_metrics"]
    claim(peak_rule.get("relative_error") == "predicted/observed - 1"
          and "first occurrence on tie" in peak_rule.get("definition", "")
          and "boundary" in peak_rule.get("boundary_rule", ""),
          "le pic est le maximum échantillonné avec règle de borne")
    claim(crit.get("predictive_accuracy_pass_fail_threshold") is None
          and "No predictive accuracy" in crit.get("threshold_policy", ""),
          "aucun seuil de précision prédictive n'est appliqué")
    diag_crit = crit["documented_diagnostic_flags_inherited"]
    claim(diag_crit.get("prepeak_absolute_relative_energy_gap_max") == 0.001
          and diag_crit.get("global_absolute_relative_energy_gap_max") == 0.05
          and diag_crit.get("mechanical_residual_max") == 1e-10
          and diag_crit.get("damage_residual_max") == 1e-9
          and diag_crit.get("force_balance_abs_N") == 1e-5
          and diag_crit.get("unilateral_tension_abs_N") == 1e-5
          and "diagnostic flags only" in diag_crit.get("status", ""),
          "les seuils énergétiques et mécaniques hérités restent des drapeaux")
    claim("identical specimen" in crit.get("repeatability_definition", "")
          and "replicate acquisitions" in crit.get("experimental_uncertainty", ""),
          "répétabilité et incertitude expérimentale sont définies séparément")

    prov_path = d.root / SOURCES["uncertainty_provenance"][0]
    claim(prov_path.is_file(), "le manifeste de provenance de la confrontation existe")
    prov_sha = hashlib.sha256(prov_path.read_bytes()).hexdigest()
    claim(raw["inputs"].get("provenance_manifest_sha256") == prov_sha,
          "l'empreinte du manifeste de provenance correspond aux résultats")
    prov = d.data("uncertainty_provenance")
    claim(isinstance(prov, dict)
          and prov.get("schema") == "catory-notched-beam-uncertainty-provenance-1"
          and "no local paths" in prov.get("note", "")
          and prov.get("archive_sha256") == raw["inputs"]["archive"]["sha256"]
          and _is_sha256(prov.get("archive_sha256")),
          "le manifeste portable lie l'archive sans chemin local")
    archive_sha = raw["inputs"]["archive"]["sha256"]
    claim(_is_sha256(archive_sha) and raw["inputs"]["archive"].get("samples_redistributed") is False
          and raw["inputs"]["archive"].get("record_digests", {}).keys()
          == {"Ep121", "Ep134", "Ep235"}
          and all(_is_sha256(v) for v in raw["inputs"]["archive"]["record_digests"].values()),
          "l'archive publique est épinglée et aucun échantillon n'est redistribué")
    prov_inputs = prov.get("inputs")
    solver_fp = raw.get("solver_fingerprints")
    claim(isinstance(prov_inputs, dict) and isinstance(solver_fp, dict)
          and set(prov_inputs) == set(solver_fp) and len(solver_fp) == 11,
          "les onze rôles logiques relient entrées et empreintes solveur")
    for name, item in prov_inputs.items():
        claim("/" not in name and ".." not in name,
              f"rôle logique sans chemin : {name}")
        expected_kind = ("committed_in_repository" if name == "Ep121-h8-direct"
                         else "preserved_external")
        claim(item.get("kind") == expected_kind and _is_sha256(item.get("sha256"))
              and _is_sha256(item.get("solver_sha256"))
              and solver_fp.get(name) == item.get("solver_sha256"),
              f"provenance et empreinte solveur concordent pour {name}")
        if name == "Ep121-h8-direct":
            claim(_is_sha256(item.get("input_sha256")),
                  "l'agrégat h8 porte son empreinte d'entrée")
        else:
            claim("input_sha256" not in item,
                  f"liaison solveur déclarative sans entrée embarquée pour {name}")

    replay_note = d.text("uncertainty_replay_note")
    replay_code = d.text("uncertainty_replay")
    minimal_path = d.root / SOURCES["uncertainty_replay_minimal"][0]
    claim(minimal_path.is_file(), "l'extrait minimal du rejeu existe")
    minimal_sha = hashlib.sha256(minimal_path.read_bytes()).hexdigest()
    pinned = re.search(r'MINIMAL_SHA256\s*=\s*\(\s*"([0-9a-f]{64})"\s*\)', replay_code)
    claim(pinned is not None and pinned.group(1) == minimal_sha
          and minimal_sha in replay_note
          and archive_sha in replay_note
          and "python3 -I python/studies/notched_beam/uncertainty/replay/replay.py" in replay_note
          and "report_identical_to_results_json: true" in replay_note
          and "929cc15dd8ae44b602171d56eaab3ccbd5af37ffda51d5d98fcd14fbab5446e7" in replay_note
          and "a1ce2868e040ca1265cd5e661c5d9cc5bb1bdaf0326c7c85c17e1e425155314a" in replay_note
          and "not a new finite-element solve" in replay_note
          and "no experimental curve" in replay_note
          and "declarative" in replay_note,
          "le rejeu minimal, son empreinte et son identité avec les résultats sont documentés")
    note = d.text("uncertainty_note")
    claim("between-specimen" in note and "instrumental uncertainty" in note
          and "Ep134" in note and "Ep235" in note and "Ep121" in note
          and "h=8 mm" in note and "No extrapolation" in note,
          "la note de confrontation décrit dispersion, absence d'extrapolation et h8 isolé")

    cal = raw["calibration_ep134"]
    params = cal["parameters_recomputed_from_ep134_peak_only"]
    claim(cal.get("role") == "calibration" and cal.get("specimen") == "Ep134"
          and cal.get("separate_from_controls") is True
          and cal.get("comparable_experimental_group") == "half_notched_n3"
          and cal.get("parameters_recomputed_from_ep134_peak_only") is not None
          and cal.get("matches_preserved_fit_report") is True
          and cal.get("reference_solver_sha256") == solver_fp["Ep134-reference"]
          and cal.get("fit_report_solver_sha256") == solver_fp["fit-report"]
          and cal.get("fit_report_sha256") == raw["inputs"]["fit_report_sha256"]
          and cal.get("reference_case_sha256") == raw["inputs"]["reference_sha256"],
          "le calage Ep134 est séparé, reproduit le rapport et partage ses empreintes")
    claim(cal["reference_solver_sha256"].startswith("fcf858a4")
          and all(value.startswith("fcf858a4") for name, value in solver_fp.items()
                  if name != "Ep121-h8-direct")
          and solver_fp["Ep121-h8-direct"].startswith("505ba9a6"),
          "le binaire principal est l'historique pré-J2, seul l'agrégat h8 isolé diffère")
    for field in ("scale", "gc_J_m2", "travel_m", "reference_gc_J_m2",
                  "measured_peak_N", "reference_peak_N"):
        claim(isinstance(params.get(field), (int, float))
              and math.isfinite(params[field]) and params[field] > 0,
              f"paramètre de calage fini et positif : {field}")
    scale = params["scale"]
    claim(math.isclose(scale, params["measured_peak_N"] / params["reference_peak_N"],
                       rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(params["gc_J_m2"],
                           params["reference_gc_J_m2"] * scale * scale,
                           rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(params["travel_m"], scale * 1e-4,
                           rel_tol=1e-12, abs_tol=0.0)
          and params["reference_gc_J_m2"] == 100.0,
          "l'échelle, Gc et la course finale sont recalculés depuis le pic Ep134")
    cal_case = cal["case"]
    claim(cal_case.get("specimen") == "Ep134" and cal_case.get("role") == "calibration"
          and cal_case.get("source_sha256") == prov_inputs["Ep134-calibration"]["sha256"]
          and cal_case.get("solver_sha256") == solver_fp["Ep134-calibration"]
          and cal_case.get("calibration_peak_is_imposed_by_fit") is True
          and cal_case.get("method") == "direct" and cal_case.get("h_m") == 0.01
          and cal_case.get("n_steps") == 20
          and math.isclose(cal_case["predicted_peak_N"], params["measured_peak_N"],
                           rel_tol=1e-11, abs_tol=0.0)
          and math.isclose(cal_case["observed_peak_N"], params["measured_peak_N"],
                           rel_tol=1e-12, abs_tol=0.0)
          and abs(cal_case.get("relative_peak_error", 1.0)) < 1e-12,
          "le pic Ep134 est imposé par le calage et ne vaut pas validation")
    cal_cov = cal_case["coverage"]
    claim(cal_cov.get("observed_peak_in_common_domain") == "outside_above"
          and cal_cov.get("common_domain_m") == cal_cov.get("simulated_increasing_coverage_m")
          and cal_cov.get("observed_peak_outside_common_m") > 0
          and cal_case["common_domain_metrics"]["evaluated_points"] == 101
          and cal_case["common_domain_metrics"]["rms_N"] > 0
          and cal_case["diagnostics"].get("meets_documented_diagnostics") is True,
          "les métriques Ep134 restent dans le calage et hors du pic mesuré")

    controls = raw.get("controls")
    expected_controls = {
        "Ep235-h10-direct", "Ep121-h10-direct", "Ep121-h10-pcg",
        "Ep121-h20-direct", "Ep121-h15-direct", "Ep121-h12p5-direct",
        "Ep121-h8-direct", "Ep121-h10-refined28-direct"}
    input_controls = raw["inputs"]["control_cases"]
    claim(isinstance(controls, dict) and set(controls) == expected_controls
          and set(input_controls) == expected_controls,
          "les huit contrôles publiés sont présents")
    for label, control in controls.items():
        inp = input_controls[label]
        expected_role = ("same_size_check" if control.get("specimen") == "Ep235"
                         else "size_transfer_check")
        claim(control.get("role") == expected_role
              and control.get("specimen") in ("Ep235", "Ep121")
              and control.get("source_sha256") == inp.get("sha256")
              and control.get("source_sha256") == prov_inputs[label]["sha256"]
              and control.get("solver_sha256") == inp.get("solver_sha256")
              and control.get("solver_sha256") == solver_fp[label]
              and control.get("method") == inp.get("method")
              and control.get("h_m") == inp.get("h_m")
              and control.get("n_steps") == inp.get("n_steps")
              == (28 if label == "Ep121-h10-refined28-direct" else 20)
              and control.get("input_sha256") == inp.get("input_sha256"),
              f"contrôle {label} : entrée, solveur et protocole concordent")
        pred, obs = control.get("predicted_peak_N"), control.get("observed_peak_N")
        claim(isinstance(pred, (int, float)) and isinstance(obs, (int, float))
              and math.isfinite(pred) and math.isfinite(obs) and pred > 0 and obs > 0,
              f"contrôle {label} : pics finis et positifs")
        claim(math.isclose(control["peak_force_difference_N"], pred - obs,
                           rel_tol=1e-12, abs_tol=1e-9)
              and math.isclose(control["relative_peak_error"], pred / obs - 1,
                               rel_tol=1e-12, abs_tol=1e-15),
              f"contrôle {label} : écart de pic recalculé")
        boundary = control.get("predicted_peak_is_boundary")
        if boundary:
            claim(control.get("predicted_peak_position") == "boundary"
                  and control.get("predicted_peak_boundary_end") == "end"
                  and control.get("relative_peak_error_interior") is None,
                  f"contrôle {label} : pic à la borne finale sans erreur intérieure")
        else:
            claim(control.get("predicted_peak_position") == "interior"
                  and control.get("predicted_peak_boundary_end") is None
                  and control.get("relative_peak_error_interior") is not None
                  and math.isclose(control["relative_peak_error_interior"],
                                   control["relative_peak_error"],
                                   rel_tol=1e-12, abs_tol=1e-15),
                  f"contrôle {label} : erreur de pic intérieur cohérente")
        cov = control["coverage"]
        domain = cov["common_domain_m"]
        metrics = control["common_domain_metrics"]
        claim(cov.get("simulated_cmod_reversals") == 0
              and isinstance(cov.get("experimental_cmod_reversals"), int)
              and cov["experimental_cmod_reversals"] >= 0
              and 0 < domain[0] < domain[1]
              and domain == cov["simulated_increasing_coverage_m"]
              and metrics.get("evaluated_points") == 101
              and metrics.get("units") == "N"
              and metrics.get("residual_definition") == "simulated minus experimental"
              and all(math.isfinite(metrics[k]) for k in
                      ("bias_N", "rms_N", "maximum_absolute_residual_N"))
              and metrics["rms_N"] >= 0
              and metrics["maximum_absolute_residual_N"] >= abs(metrics["bias_N"]) - 1e-9,
              f"contrôle {label} : domaine commun et erreurs sur 101 points cohérents")
        peak_cmod = control["predicted_peak_cmod_m"]
        observed_cmod = control["observed_peak_cmod_m"]
        claim(domain[0] <= peak_cmod <= domain[1]
              and cov.get("predicted_peak_in_common") is True
              and cov.get("predicted_peak_in_common_domain") in ("interior", "upper_boundary")
              and cov.get("predicted_peak_in_common_domain") == (
                  "upper_boundary" if boundary else "interior"),
              f"contrôle {label} : pic prédit dans le domaine commun")
        position = cov.get("observed_peak_in_common_domain")
        if position == "outside_above":
            claim(observed_cmod > domain[1]
                  and math.isclose(cov["observed_peak_outside_common_m"],
                                   observed_cmod - domain[1],
                                   rel_tol=1e-12, abs_tol=1e-15)
                  and math.isclose(cov["common_upper_over_observed_peak_cmod"],
                                   domain[1] / observed_cmod,
                                   rel_tol=1e-12)
                  and cov["common_upper_over_observed_peak_cmod"] < 1,
                  f"contrôle {label} : pic observé hors domaine au-dessus, sans extrapolation")
        elif position == "interior":
            claim(domain[0] <= observed_cmod <= domain[1]
                  and cov["observed_peak_outside_common_m"] == 0.0
                  and cov["common_upper_over_observed_peak_cmod"] >= 1,
                  f"contrôle {label} : pic observé dans le domaine commun")
        else:
            claim(False, f"contrôle {label} : position du pic observé reconnue")
        diag = control["diagnostics"]
        claim(math.isclose(diag["energy_max_gap_rel_stored_prepeak"],
                           abs(diag["energy_max_gap_rel_stored_prepeak_signed"]),
                           rel_tol=1e-12, abs_tol=0.0)
              and math.isclose(diag["energy_max_gap_rel_stored_over_path"],
                               abs(diag["energy_max_gap_rel_stored_over_path_signed"]),
                               rel_tol=1e-12, abs_tol=0.0)
              and diag["energy_prepeak_gap_within_0_1pct"]
              is (diag["energy_max_gap_rel_stored_prepeak"] <= 0.001)
              and diag["energy_global_gap_within_5pct"]
              is (diag["energy_max_gap_rel_stored_over_path"] <= 0.05)
              and diag["mechanical_within_1e-10"]
              is (0 <= diag["max_mechanical_residual"] <= 1e-10)
              and diag["damage_within_1e-9"]
              is (0 <= diag["max_damage_residual"] <= 1e-9)
              and diag["force_balance_within_tolerance"]
              is (diag["max_abs_force_imbalance_N"] <= 1e-5)
              and diag["unilateral_no_tension_within_tolerance"]
              is (diag["max_tensile_pad_N"] <= 1e-5)
              and diag["min_pad_gap_within_tolerance"] is (diag["min_pad_gap_m"] >= 0.0)
              and diag.get("irreversibility_checked") is True
              and diag["meets_documented_diagnostics"] is all(
                  diag[k] for k in (
                      "energy_prepeak_gap_within_0_1pct",
                      "energy_global_gap_within_5pct",
                      "mechanical_within_1e-10", "damage_within_1e-9",
                      "force_balance_within_tolerance",
                      "unilateral_no_tension_within_tolerance",
                      "min_pad_gap_within_tolerance", "irreversibility_checked")),
              f"contrôle {label} : drapeaux énergétiques et mécaniques cohérents")

    ep235 = controls["Ep235-h10-direct"]
    ratio = ep235.get("thickness_ratio_ep235_over_ep134")
    scaled_ep134 = ep235.get("ep134_thickness_scaled_peak_N")
    claim(isinstance(ratio, (int, float)) and math.isfinite(ratio) and 0 < ratio < 2
          and isinstance(scaled_ep134, (int, float)) and math.isfinite(scaled_ep134)
          and math.isclose(scaled_ep134, params["measured_peak_N"] * ratio,
                           rel_tol=1e-12)
          and math.isclose(ep235["predicted_peak_N"], scaled_ep134,
                           rel_tol=1e-12)
          and math.isclose(ep235["predicted_peak_relative_to_thickness_scaled_ep134"],
                           ep235["predicted_peak_N"] / scaled_ep134 - 1,
                           rel_tol=1e-9, abs_tol=1e-12)
          and abs(ep235["predicted_peak_relative_to_thickness_scaled_ep134"]) < 1e-12,
          "le pic Ep235 suit le pic Ep134 mis à l'échelle par l'épaisseur mesurée")
    ep121 = controls["Ep121-h10-direct"]
    claim(ep121["coverage"]["observed_peak_in_common_domain"] == "outside_above"
          and ep121["coverage"]["observed_peak_outside_common_m"] > 0
          and ep121["coverage"]["common_upper_over_observed_peak_cmod"] < 1,
          "le pic mesuré Ep121 reste hors du domaine commun")
    direct_pcg = controls["Ep121-h10-pcg"]
    claim(math.isclose(direct_pcg["predicted_peak_N"], ep121["predicted_peak_N"],
                       rel_tol=1e-12)
          and math.isclose(direct_pcg["common_domain_metrics"]["rms_N"],
                           ep121["common_domain_metrics"]["rms_N"],
                           rel_tol=1e-9)
          and math.isclose(direct_pcg["predicted_peak_cmod_m"],
                           ep121["predicted_peak_cmod_m"],
                           rel_tol=1e-12, abs_tol=1e-18),
          "les contrôles Ep121 direct et PCG concordent sur les agrégats")

    sens = raw["numerical_sensitivity"]
    method = sens["solver_method"]
    claim(isinstance(method, list) and len(method) == 1
          and method[0].get("direct_label") == "Ep121-h10-direct"
          and method[0].get("pcg_label") == "Ep121-h10-pcg"
          and method[0].get("solver_sha256") == ep121["solver_sha256"]
          == direct_pcg["solver_sha256"],
          "la sensibilité direct-PCG partage le même spécimen, maillage et solveur")
    m = method[0]
    claim(math.isclose(m["peak_force_difference_pcg_minus_direct_N"],
                       direct_pcg["predicted_peak_N"] - ep121["predicted_peak_N"],
                       rel_tol=1e-9, abs_tol=1e-18)
          and math.isclose(m["peak_force_relative_difference"],
                           (direct_pcg["predicted_peak_N"] - ep121["predicted_peak_N"])
                           / ep121["predicted_peak_N"],
                           rel_tol=1e-9, abs_tol=1e-18)
          and math.isclose(m["peak_cmod_difference_pcg_minus_direct_m"],
                           direct_pcg["predicted_peak_cmod_m"] - ep121["predicted_peak_cmod_m"],
                           rel_tol=1e-9, abs_tol=1e-21)
          and math.isclose(m["common_domain_rms_difference_pcg_minus_direct_N"],
                           direct_pcg["common_domain_metrics"]["rms_N"]
                           - ep121["common_domain_metrics"]["rms_N"],
                           rel_tol=1e-9, abs_tol=1e-15)
          and math.isclose(m["common_domain_bias_difference_pcg_minus_direct_N"],
                           direct_pcg["common_domain_metrics"]["bias_N"]
                           - ep121["common_domain_metrics"]["bias_N"],
                           rel_tol=1e-9, abs_tol=1e-15)
          and math.isfinite(m["final_force_difference_pcg_minus_direct_N"])
          and math.isfinite(m["final_cmod_difference_pcg_minus_direct_m"])
          and "not repeatability" in m.get("interpretation", ""),
          "la sensibilité direct-PCG est recalculée et n'est pas une répétition")

    mesh = sens["mesh"][0]
    levels = mesh["levels"]
    expected_levels = [
        ("Ep121-h20-direct", 0.02), ("Ep121-h15-direct", 0.015),
        ("Ep121-h12p5-direct", 0.0125), ("Ep121-h10-direct", 0.01)]
    claim(isinstance(levels, list) and len(levels) == 4
          and [(lvl.get("label"), lvl.get("h_m")) for lvl in levels] == expected_levels
          and mesh.get("solver_sha256") == ep121["solver_sha256"]
          and mesh.get("no_convergence_claim") is True,
          "les quatre niveaux spatiaux à solveur constant sont présents")
    for lvl in levels:
        ctrl = controls[lvl["label"]]
        claim(math.isclose(lvl["predicted_peak_N"], ctrl["predicted_peak_N"],
                           rel_tol=1e-12)
              and lvl["h_m"] == ctrl["h_m"]
              and lvl["predicted_peak_is_boundary"] is ctrl["predicted_peak_is_boundary"]
              and math.isclose(lvl["common_domain_rms_N"],
                               ctrl["common_domain_metrics"]["rms_N"], rel_tol=1e-12)
              and lvl["energy_prepeak_gap_within_0_1pct"]
              is ctrl["diagnostics"]["energy_prepeak_gap_within_0_1pct"]
              and lvl["energy_global_gap_within_5pct"]
              is ctrl["diagnostics"]["energy_global_gap_within_5pct"]
              and lvl["meets_documented_diagnostics"]
              is ctrl["diagnostics"]["meets_documented_diagnostics"],
              f"niveau spatial {lvl['label']} : agrégats et diagnostics concordent")
    peaks = [lvl["predicted_peak_N"] for lvl in levels]
    interior_peaks = [lvl["predicted_peak_N"] for lvl in levels
                      if not lvl["predicted_peak_is_boundary"]]
    h10_peak = ep121["predicted_peak_N"]
    claim(mesh.get("interior_levels_h_m") == [0.015, 0.0125, 0.01]
          and mesh.get("levels_meeting_documented_diagnostics_h_m") == [0.01]
          and math.isclose(mesh["predicted_peak_range_all_levels_N"],
                           max(peaks) - min(peaks), rel_tol=1e-12)
          and math.isclose(mesh["predicted_peak_range_all_levels_relative_to_h10"],
                           (max(peaks) - min(peaks)) / h10_peak, rel_tol=1e-12)
          and math.isclose(mesh["predicted_peak_range_interior_levels_N"],
                           max(interior_peaks) - min(interior_peaks), rel_tol=1e-12)
          and math.isclose(mesh["predicted_peak_range_interior_levels_relative_to_h10"],
                           (max(interior_peaks) - min(interior_peaks)) / h10_peak,
                           rel_tol=1e-12)
          and mesh.get("predicted_peak_range_diagnostic_pass_interior_N") is None
          and "not repeatability" in mesh.get("interpretation", ""),
          "les plages spatiales sont recalculées, bornes et conformité séparées")

    isolated = sens["changed_solver_isolated"]
    claim(isinstance(isolated, list) and len(isolated) == 1,
          "un seul niveau h8 isolé est présent")
    iso = isolated[0]
    h8_ctrl = controls["Ep121-h8-direct"]
    claim(iso.get("baseline_label") == "Ep121-h10-direct"
          and iso.get("changed_label") == "Ep121-h8-direct"
          and iso.get("baseline_solver_sha256") == ep121["solver_sha256"]
          and iso.get("changed_solver_sha256") == h8_ctrl["solver_sha256"]
          == solver_fp["Ep121-h8-direct"]
          and iso["changed_solver_sha256"] != iso["baseline_solver_sha256"]
          and iso.get("changed_h_m") == 0.008 == h8_ctrl["h_m"]
          and h8_ctrl["label"] not in [lvl["label"] for lvl in levels]
          and math.isclose(iso["peak_force_difference_changed_minus_baseline_N"],
                           h8_ctrl["predicted_peak_N"] - ep121["predicted_peak_N"],
                           rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(iso["peak_force_relative_difference"],
                           (h8_ctrl["predicted_peak_N"] - ep121["predicted_peak_N"])
                           / ep121["predicted_peak_N"], rel_tol=1e-12)
          and math.isclose(iso["common_domain_rms_difference_changed_minus_baseline_N"],
                           h8_ctrl["common_domain_metrics"]["rms_N"]
                           - ep121["common_domain_metrics"]["rms_N"], rel_tol=1e-12)
          and "isolated" in iso.get("interpretation", ""),
          "le niveau h8 à solveur changé est isolé des plages spatiales")
    h8_input = raw["inputs"]["control_cases"]["Ep121-h8-direct"]
    claim(h8_ctrl["input_sha256"] == h8_input["input_sha256"]
          == prov_inputs["Ep121-h8-direct"]["input_sha256"]
          and h8_input["format"] == "h8_direct_aggregate",
          "l'agrégat h8 relie son entrée et son solveur au manifeste")

    load_step = sens["load_step"]
    claim(isinstance(load_step, list) and len(load_step) == 1,
          "un seul essai de sensibilité au pas est présent")
    ls = load_step[0]
    grids = ls.get("grids", [])
    claim(ls.get("solver_sha256") == ep121["solver_sha256"]
          and ls.get("h_m") == 0.01
          and ls.get("baseline_label") == "Ep121-h10-direct"
          and ls.get("refined_label") == "Ep121-h10-refined28-direct"
          and isinstance(grids, list) and len(grids) == 2
          and [g.get("label") for g in grids]
          == ["Ep121-h10-direct", "Ep121-h10-refined28-direct"]
          and [g.get("n_steps") for g in grids] == [20, 28],
          "la grille raffinée à pas de charge compare vingt et vingt-huit pas")
    base_grid, ref_grid = grids
    claim(math.isclose(base_grid["predicted_peak_N"], ep121["predicted_peak_N"],
                       rel_tol=1e-12)
          and math.isclose(base_grid["common_domain_rms_N"],
                           ep121["common_domain_metrics"]["rms_N"], rel_tol=1e-12)
          and math.isclose(ref_grid["predicted_peak_N"],
                           controls["Ep121-h10-refined28-direct"]["predicted_peak_N"],
                           rel_tol=1e-12)
          and math.isclose(ref_grid["common_domain_rms_N"],
                           controls["Ep121-h10-refined28-direct"]["common_domain_metrics"]["rms_N"],
                           rel_tol=1e-12)
          and math.isclose(ls["peak_force_difference_refined_minus_baseline_N"],
                           ref_grid["predicted_peak_N"] - base_grid["predicted_peak_N"],
                           rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(ls["peak_force_relative_difference"],
                           (ref_grid["predicted_peak_N"] - base_grid["predicted_peak_N"])
                           / base_grid["predicted_peak_N"], rel_tol=1e-12)
          and math.isclose(ls["peak_cmod_difference_refined_minus_baseline_m"],
                           ref_grid["predicted_peak_cmod_m"] - base_grid["predicted_peak_cmod_m"],
                           rel_tol=1e-12, abs_tol=1e-18)
          and math.isclose(ls["final_force_difference_refined_minus_baseline_N"],
                           ref_grid["final_force_N"] - base_grid["final_force_N"],
                           rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(ls["final_cmod_difference_refined_minus_baseline_m"],
                           ref_grid["final_cmod_m"] - base_grid["final_cmod_m"],
                           rel_tol=1e-12, abs_tol=1e-18)
          and ref_grid["common_domain_rms_N"] > base_grid["common_domain_rms_N"]
          and "not repeatability" in ls.get("interpretation", ""),
          "la sensibilité au pas de charge est recalculée sans répétabilité")

    dispersion = raw["experimental_group_dispersion"]
    groups = dispersion.get("groups")
    expected_groups = [
        "half_notched_n1", "fifth_notched_n1", "un_notched_n1",
        "half_notched_n2", "fifth_notched_n2", "un_notched_n2",
        "half_notched_n3", "fifth_notched_n3", "un_notched_n3",
        "half_notched_n4", "fifth_notched_n4", "un_notched_n4"]
    claim(isinstance(groups, list) and len(groups) == 12
          and [g.get("key") for g in groups] == expected_groups
          and dispersion.get("archive_sha256") == archive_sha
          and dispersion.get("units") == {
              "peak_force": "N", "peak_cmod": "m", "coefficient_of_variation": "1"}
          and dispersion.get("specimen_groups") == {
              "Ep121": "half_notched_n2", "Ep134": "half_notched_n3",
              "Ep235": "half_notched_n3"},
          "les douze groupes de dispersion et leurs spécimens sont reconnus")
    disp_crit = dispersion["criteria"]
    claim(disp_crit.get("individual_curves_published") is False
          and disp_crit.get("explicit_specimen_to_value_mapping_table_stored") is False
          and disp_crit.get("n2_individual_values_published_as_min_max") is True
          and disp_crit.get("target_n2_values_identifiable_from_calibration_controls") is True
          and "between-specimen scatter" in disp_crit.get("comparability_limits", "")
          and "not same-specimen repeatability" in disp_crit.get("comparability_limits", "")
          and "instrumental uncertainty" in disp_crit.get("comparability_limits", "")
          and "individual curves" in disp_crit.get("envelope_interpretation", ""),
          "la dispersion reste interéprouvettes, sans courbe ni table spécimen-valeur")
    for group in groups:
        count = group.get("n_specimens")
        claim(isinstance(count, int) and 2 <= count <= 5,
              f"groupe {group.get('key')} : effectif réduit")
        for field in ("peak_force_N", "peak_cmod_m"):
            stats = group.get(field)
            claim(stats.get("count") == count
                  and stats.get("sample_standard_deviation_denominator") == "n-1"
                  and all(math.isfinite(stats[k]) for k in
                          ("minimum", "maximum", "range", "mean",
                           "sample_standard_deviation", "coefficient_of_variation"))
                  and stats["minimum"] <= stats["mean"] <= stats["maximum"]
                  and stats["range"] >= 0
                  and math.isclose(stats["range"], stats["maximum"] - stats["minimum"],
                                   rel_tol=1e-12, abs_tol=1e-12)
                  and stats["sample_standard_deviation"] >= 0
                  and math.isclose(stats["coefficient_of_variation"],
                                   stats["sample_standard_deviation"] / stats["mean"],
                                   rel_tol=1e-12),
                  f"groupe {group.get('key')} : statistiques {field} cohérentes")
            if count == 2:
                claim(math.isclose(stats["sample_standard_deviation"],
                                   stats["range"] / math.sqrt(2), rel_tol=1e-12),
                      f"groupe {group.get('key')} : écart-type n=2 vérifié")
    group_by_key = {g["key"]: g for g in groups}
    n3_force = group_by_key["half_notched_n3"]["peak_force_N"]
    n2_force = group_by_key["half_notched_n2"]["peak_force_N"]
    claim(math.isclose(n3_force["minimum"], controls["Ep235-h10-direct"]["observed_peak_N"],
                       rel_tol=1e-12)
          and math.isclose(n3_force["maximum"], params["measured_peak_N"], rel_tol=1e-12)
          and group_by_key["half_notched_n3"]["n_specimens"] == 2
          and group_by_key["half_notched_n2"]["n_specimens"] == 5
          and n2_force["minimum"] <= controls["Ep121-h10-direct"]["observed_peak_N"]
          <= n2_force["maximum"],
          "les pics Ep134, Ep235 et Ep121 appartiennent à leurs groupes de dispersion")

    repeat = raw["repeatability"]
    exp_unc = raw["experimental_uncertainty"]
    inst_unc = raw["instrumental_uncertainty"]
    claim(repeat.get("comparable_repetitions_available") is False
          and repeat.get("groups_with_repeats") == []
          and "No distinct repeated runs" in repeat.get("reason", ""),
          "aucune répétition simulée comparable n'est disponible")
    claim(exp_unc.get("available") is False and exp_unc.get("estimated") is False
          and inst_unc.get("available") is False and inst_unc.get("estimated") is False
          and "instrumental uncertainty" in inst_unc.get("reason", ""),
          "incertitudes expérimentale et instrumentale ne sont ni disponibles ni estimées")
    claim(exp_unc["reason"] != inst_unc["reason"]
          and "same specimen" in exp_unc["reason"]
          and "instrument calibration" in inst_unc["reason"],
          "dispersion interéprouvettes et incertitude instrumentale restent distinctes")

    limitations = raw.get("limitations")
    claim(isinstance(limitations, list) and len(limitations) == 8
          and all(isinstance(item, str) for item in limitations)
          and any("Offline re-analysis" in item for item in limitations)
          and any("Raw experimental samples" in item and "not stored here" in item
                  for item in limitations)
          and any("non-blind" in item for item in limitations)
          and any("no extrapolation" in item.lower() for item in limitations)
          and any("between-specimen" in item for item in limitations)
          and any("no comparable simulated repetitions" in item for item in limitations)
          and any("h = 8 mm" in item and "isolated" in item for item in limitations)
          and any("thickness ratio" in item for item in limitations),
          "les limites hors ligne, non aveugles, sans extrapolation et h8 isolé sont conservées")


def uncertainty_study(d):
    check_uncertainty(d)
    key = "uncertainty"
    controls = d.get(key, "controls")
    cal = d.get(key, "calibration_ep134")

    control_rows = []
    for label in ("Ep235-h10-direct", "Ep121-h10-direct", "Ep121-h10-pcg"):
        p = f"controls/{label}/"
        position = controls[label]["coverage"]["observed_peak_in_common_domain"]
        position_text = "dans le domaine" if position == "interior" else "hors domaine au-dessus"
        control_rows.append([
            f'{d.s(key, p + "specimen")} — h = {d.n(key, p + "h_m", "g", "mm")} mm — '
            f'{d.s(key, p + "method")}',
            d.n(key, p + "predicted_peak_N", "f2"),
            d.n(key, p + "observed_peak_N", "f2"),
            d.n(key, p + "relative_peak_error_interior", "f3", "pct"),
            d.n(key, p + "predicted_peak_cmod_m", "f2", "micro") + " / "
            + d.n(key, p + "observed_peak_cmod_m", "f2", "micro"),
            d.n(key, p + "coverage/common_domain_m/0", "f2", "micro") + " à "
            + d.n(key, p + "coverage/common_domain_m/1", "f2", "micro"),
            position_text,
            d.n(key, p + "common_domain_metrics/bias_N", "f1") + " / "
            + d.n(key, p + "common_domain_metrics/rms_N", "f1") + " / "
            + d.n(key, p + "common_domain_metrics/maximum_absolute_residual_N", "f1"),
        ])

    dispersion_rows = []
    for index in range(12):
        p = f"experimental_group_dispersion/groups/{index}/"
        dispersion_rows.append([
            f'<code>{d.s(key, p + "key")}</code>',
            d.n(key, p + "n_specimens"),
            d.n(key, p + "peak_force_N/minimum", "f2") + " à "
            + d.n(key, p + "peak_force_N/maximum", "f2"),
            d.n(key, p + "peak_force_N/mean", "f2"),
            d.n(key, p + "peak_force_N/sample_standard_deviation", "f2"),
            d.n(key, p + "peak_force_N/coefficient_of_variation", "f2", "pct"),
            d.n(key, p + "peak_cmod_m/minimum", "f2", "micro") + " à "
            + d.n(key, p + "peak_cmod_m/maximum", "f2", "micro"),
        ])

    mesh_labels = ("Ep121-h20-direct", "Ep121-h15-direct",
                   "Ep121-h12p5-direct", "Ep121-h10-direct")
    mesh_rows = []
    for index, label in enumerate(mesh_labels):
        p = f"numerical_sensitivity/mesh/0/levels/{index}/"
        cp = f"controls/{label}/"
        level = controls[label]
        if level.get("relative_peak_error_interior") is None:
            error_text = "borne inférieure"
        else:
            error_text = d.n(key, cp + "relative_peak_error_interior", "f3", "pct")
        mesh_rows.append([
            d.n(key, p + "h_m", "g", "mm"),
            d.n(key, p + "predicted_peak_N", "f2"),
            error_text,
            d.n(key, p + "common_domain_rms_N", "f2"),
            d.n(key, cp + "diagnostics/energy_max_gap_rel_stored_over_path", "f3", "pct"),
            d.n(key, cp + "diagnostics/energy_max_gap_rel_stored_prepeak", "f3", "pct"),
            "conformes" if level["diagnostics"]["meets_documented_diagnostics"]
            else "écart global signalé",
        ])

    return f"""
<section id="confrontation"><h2>Confrontation quantitative et rejeu hors ligne</h2>
<p>Une réanalyse hors ligne distincte, <code>python/studies/notched_beam/uncertainty/</code>,
reconfronte les sorties Catory conservées à l'archive expérimentale publique sans lancer de
solveur, sans compilation, sans réseau et sans modifier l'étude parente. Les rôles ne sont
pas attribués à l'aveugle : les trois pics mesurés avaient été inspectés avant le choix des
rôles. <code>Ep134</code> sert uniquement au calage, <code>Ep235</code> est un contrôle de
même taille et <code>Ep121</code> un contrôle de transfert en taille. Aucun paramètre n'est
ajusté à <code>Ep235</code> ou <code>Ep121</code> et aucun contrôle n'entre dans le calage.
Les sources sont le fichier <code>python/studies/notched_beam/uncertainty/results.json</code>
{d.ref(key)}, la note <code>python/studies/notched_beam/uncertainty/README.md</code>
{d.ref("uncertainty_note")} et le manifeste portable
<code>python/studies/notched_beam/uncertainty/provenance.json</code>
{d.ref("uncertainty_provenance")}.</p>
<p>La source expérimentale est l'archive publique
<span class="ref">DOI 10.5281/zenodo.24785838, licence CC BY 4.0 selon les métadonnées
Zenodo</span>, associée aux travaux de Grégoire, Rojas-Solano et Pijaudier-Cabot
<span class="ref">DOI 10.1002/nag.2180</span>. Aucune courbe expérimentale, aucun échantillon
brut, aucun champ nodal de dommage ni aucun chemin privé n'est publié ici : seuls des
agrégats scalaires nettoyés figurent dans le rapport et dans l'article.</p>

<h3>Calage <code>Ep134</code>, tenu à l'écart des contrôles</h3>
<p>Le pic seul de <code>Ep134</code> donne une échelle de
{d.n(key, "calibration_ep134/parameters_recomputed_from_ep134_peak_only/scale", "g")},
soit <code>Gc</code> = {d.n(key, "calibration_ep134/parameters_recomputed_from_ep134_peak_only/gc_J_m2", "f3")}
J/m² et une course finale de
{d.n(key, "calibration_ep134/parameters_recomputed_from_ep134_peak_only/travel_m", "f3", "micro")}
µm, à partir de la référence <code>Gc</code> =
{d.n(key, "calibration_ep134/parameters_recomputed_from_ep134_peak_only/reference_gc_J_m2", "g")}
J/m². Ces paramètres reproduisent exactement le rapport de calage conservé. Sur le cas calé,
le pic prédit vaut {d.n(key, "calibration_ep134/case/predicted_peak_N", "f2")} N, égal au pic
mesuré de {d.n(key, "calibration_ep134/case/observed_peak_N", "f2")} N par construction : ce
n'est donc pas une validation indépendante. L'ouverture prédite au pic,
{d.n(key, "calibration_ep134/case/predicted_peak_cmod_m", "f2", "micro")} µm, reste sous
l'ouverture mesurée de {d.n(key, "calibration_ep134/case/observed_peak_cmod_m", "f2", "micro")} µm ;
le domaine commun s'arrête à
{d.n(key, "calibration_ep134/case/coverage/common_domain_m/1", "f2", "micro")} µm, avec un
RMS de {d.n(key, "calibration_ep134/case/common_domain_metrics/rms_N", "f1")} N. Les métriques
du calage restent séparées dans <code>calibration_ep134</code>. Le binaire de référence et du
rapport de calage est {digest_prefix(d, key, "calibration_ep134/reference_solver_sha256")},
l'historique pré-J2 commun aux contrôles de base, au contrôle au pas raffiné et aux niveaux
spatiaux à solveur constant ; seul l'agrégat <code>h8</code> isolé emploie un autre binaire.</p>

<h3>Contrôles à paramètres figés et erreurs sur le domaine commun</h3>
<p>Les erreurs de force sont calculées sur l'intersection des premiers intervalles
strictement croissants d'ouverture des deux séries, par interpolation linéaire sur une grille
uniforme inclusive de {d.n(key, "criteria/common_domain_metrics/grid_points")} points. Aucun
tri, lissage, changement de signe, redressement ni extrapolation n'est appliqué ; les
lectures initiales et les retours d'ouverture sont conservés. Le biais est la moyenne des
résidus « simulé moins expérimental », le RMS leur racine carrée moyenne et le maximum
absolu est rapporté à part. Le pic est le maximum échantillonné, première occurrence en cas
d'égalité ; un maximum au premier ou dernier échantillon est une borne, sans erreur
relative intérieure. Aucun seuil de précision prédictive n'est appliqué : seuls les
diagnostics hérités du protocole sont signalés.</p>
{table("Contrôles de base : pics et erreurs sur le domaine commun, sans extrapolation",
       ["contrôle", "pic prédit (N)", "pic mesuré (N)", "écart de pic (%)",
        "ouverture au pic prédite / mesurée (µm)", "domaine commun (µm)",
        "pic mesuré", "biais / RMS / max abs. (N)"],
       control_rows, d.ref(key))}
<p>Pour <code>Ep235</code>, de même géométrie plane, le modèle homogène surestime le pic
mesuré de {d.n(key, "controls/Ep235-h10-direct/relative_peak_error_interior", "f3", "pct")} %.
Le pic prédit de {d.n(key, "controls/Ep235-h10-direct/predicted_peak_N", "f2")} N vaut
presque exactement le pic mesuré de <code>Ep134</code> multiplié par le rapport d'épaisseur
mesuré de {d.n(key, "controls/Ep235-h10-direct/thickness_ratio_ep235_over_ep134", "g")} :
{d.n(key, "controls/Ep235-h10-direct/ep134_thickness_scaled_peak_N", "f2")} N, à un écart
relatif de
{d.n(key, "controls/Ep235-h10-direct/predicted_peak_relative_to_thickness_scaled_ep134", "s2")}.
Le modèle homogène fait donc suivre les réactions à l'épaisseur ; l'écart de
{d.n(key, "controls/Ep235-h10-direct/relative_peak_error_interior", "f3", "pct")} % reflète
surtout la différence entre les pics mesurés de <code>Ep134</code> et <code>Ep235</code> à
épaisseurs presque identiques, plutôt qu'une prédiction constitutive indépendante.</p>
<p>Pour <code>Ep121</code>, le pic mesuré de
{d.n(key, "controls/Ep121-h10-direct/observed_peak_N", "f2")} N à
{d.n(key, "controls/Ep121-h10-direct/observed_peak_cmod_m", "f2", "micro")} µm se situe
{d.n(key, "controls/Ep121-h10-direct/coverage/observed_peak_outside_common_m", "f2", "micro")} µm
au-dessus du domaine commun. Sa borne supérieure,
{d.n(key, "controls/Ep121-h10-direct/coverage/common_domain_m/1", "f2", "micro")} µm, n'atteint
que {d.n(key, "controls/Ep121-h10-direct/coverage/common_upper_over_observed_peak_cmod", "f3", "pct")} %
de cette ouverture de pic ; le pic mesuré est donc hors du domaine, et aucune extrapolation
n'est faite. Le pic prédit de
{d.n(key, "controls/Ep121-h10-direct/predicted_peak_N", "f2")} N reste dans le domaine, mais
le biais de {d.n(key, "controls/Ep121-h10-direct/common_domain_metrics/bias_N", "f1")} N, le
RMS de {d.n(key, "controls/Ep121-h10-direct/common_domain_metrics/rms_N", "f1")} N et l'écart
maximal de
{d.n(key, "controls/Ep121-h10-direct/common_domain_metrics/maximum_absolute_residual_N", "f1")} N
ne couvrent que les {d.n(key, "criteria/common_domain_metrics/grid_points")} points du domaine
commun, pas le maximum mesuré. Les
{d.n(key, "controls/Ep121-h10-direct/coverage/experimental_cmod_reversals")} retours
d'ouverture expérimentaux sont conservés ; les trajets simulés n'en ont aucun. Les contrôles
direct et PCG de <code>Ep121</code> donnent les mêmes agrégats scalaires à l'arrondi près.</p>

<h3>Dispersion interéprouvettes, sans confusion avec l'incertitude instrumentale</h3>
<p>Les douze groupes configuration-par-taille de l'archive donnent les dispersions brutes de
pics ci-dessous, sans regroupement entre groupes. Le pic est le maximum brut dans l'ordre
d'acquisition, sans correction de poids propre, de signe, de tare ni de lissage ; l'écart-type
est l'écart-type d'échantillon de dénominateur <code>n-1</code> et le coefficient de variation
son rapport à la moyenne. Les valeurs de force sont en newtons et les ouvertures de pic en
micromètres.</p>
{table("Dispersion interéprouvettes brute des groupes de l'archive",
       ["groupe", "n", "pic force min à max (N)", "moyenne (N)", "écart-type (N)",
        "CV (%)", "ouverture au pic min à max (µm)"],
       dispersion_rows, d.ref("uncertainty_note"))}
<p>Ces enveloppes et écarts-types décrivent une variabilité <strong>interéprouvettes</strong>
pour les groupes nominaux de l'archive : ils incluent des différences de lot, de dimensions
mesurées, d'âge et de vitesse de chargement, avec de petits effectifs par groupe. Ce ne sont
ni une répétabilité sur une même éprouvette, ni une incertitude instrumentale, et aucun
intervalle de confiance n'est revendiqué. Pour les groupes à deux spécimens, le minimum et le
maximum sont nécessairement les deux valeurs individuelles ; pour les autres, ce sont les
deux extrêmes. Aucune courbe individuelle ni table explicite spécimen-valeur n'est stockée.
<code>Ep121</code> appartient au groupe
<code>{d.s(key, "experimental_group_dispersion/specimen_groups/Ep121")}</code> de
{d.n(key, "experimental_group_dispersion/groups/3/n_specimens")} spécimens ;
<code>Ep134</code> et <code>Ep235</code> forment le groupe
<code>{d.s(key, "experimental_group_dispersion/specimen_groups/Ep134")}</code> de
{d.n(key, "experimental_group_dispersion/groups/6/n_specimens")} spécimens, ce qui rend leur
paire identifiable dans le rapport ; avec deux membres dont le spécimen de calage, cette
dispersion reste descriptive et <code>Ep134</code> n'est pas un contrôle indépendant.</p>
<p>La répétabilité exige des essais distincts à spécimen, rôle, maillage, grille de pas de
charge, paramètres <code>AT2</code>, géométrie, largeur de plateau, course finale, méthode
linéaire et binaire solveur identiques : aucun essai répété comparable n'est documenté dans
les entrées fournies, donc aucune dispersion de simulation n'est fabriquée. L'archive ne
documente ni acquisitions répétées sur un même spécimen, ni calibration d'instrument,
résolution ou incertitude de mesure : l'incertitude expérimentale et l'incertitude
instrumentale sont toutes deux indisponibles et non estimées, pour des raisons distinctes.
Les écarts entre maillages, méthodes, grilles de pas ou spécimens ne sont ni des répétitions
ni des incertitudes instrumentales.</p>

<h3>Sensibilités numériques, limites énergétiques et absence de convergence</h3>
<p>À spécimen, maillage, paramètres, grille de charge et binaire solveur identiques, la
méthode PCG moins la méthode directe sur <code>Ep121</code> donne un écart de pic de
{d.n(key, "numerical_sensitivity/solver_method/0/peak_force_difference_pcg_minus_direct_N", "s2")} N
(relatif {d.n(key, "numerical_sensitivity/solver_method/0/peak_force_relative_difference", "s2")}),
un écart de force finale de
{d.n(key, "numerical_sensitivity/solver_method/0/final_force_difference_pcg_minus_direct_N", "s2")} N
et un écart de RMS commun de
{d.n(key, "numerical_sensitivity/solver_method/0/common_domain_rms_difference_pcg_minus_direct_N", "s2")} N.
C'est une sensibilité numérique à la méthode de résolution, pas une répétition ni une
incertitude expérimentale.</p>
{table("Sensibilité spatiale à solveur constant sur <code>Ep121</code> : quatre maillages, aucun ordre de convergence",
       ["h (mm)", "pic prédit (N)", "erreur au pic (%)", "RMS commun (N)",
        "écart global max / stockée (%)", "écart max avant pic (%)", "diagnostics hérités"],
       mesh_rows, d.ref(key))}
<p>Les plages de pics sont calculées séparément. Sur les quatre niveaux, l'amplitude vaut
{d.n(key, "numerical_sensitivity/mesh/0/predicted_peak_range_all_levels_N", "f2")} N, soit
{d.n(key, "numerical_sensitivity/mesh/0/predicted_peak_range_all_levels_relative_to_h10", "f3", "pct")} %
du pic du niveau de référence ; sur les trois niveaux à pic intérieur, elle vaut
{d.n(key, "numerical_sensitivity/mesh/0/predicted_peak_range_interior_levels_N", "f2")} N
({d.n(key, "numerical_sensitivity/mesh/0/predicted_peak_range_interior_levels_relative_to_h10", "f3", "pct")} %
du pic de référence). Le niveau grossier à maximum à la borne finale n'est qu'une borne
inférieure de pic ; sa conformité énergétique aux diagnostics hérités (écart global de
{d.n(key, "controls/Ep121-h20-direct/diagnostics/energy_max_gap_rel_stored_over_path", "f3", "pct")} %)
ne fournit pas de pic intérieur. Parmi les trois niveaux à pic intérieur, seul h = {d.n(key, "numerical_sensitivity/mesh/0/levels/3/h_m", "g", "mm")} mm
satisfait tous les diagnostics hérités : aucune plage multi-niveaux conforme n'est rapportée.
Les seuils hérités restent des drapeaux de diagnostic : écart avant pic au plus
{d.n(key, "criteria/documented_diagnostic_flags_inherited/prepeak_absolute_relative_energy_gap_max", "f1", "pct")} %
de l'énergie stockée, écart global au plus
{d.n(key, "criteria/documented_diagnostic_flags_inherited/global_absolute_relative_energy_gap_max", "g", "pct")} %,
résidus mécanique et de dommage sous
{d.n(key, "criteria/documented_diagnostic_flags_inherited/mechanical_residual_max", "s2")} et
{d.n(key, "criteria/documented_diagnostic_flags_inherited/damage_residual_max", "s2")} ; les
niveaux à h = {d.n(key, "numerical_sensitivity/mesh/0/levels/1/h_m", "g", "mm")} mm et
h = {d.n(key, "numerical_sensitivity/mesh/0/levels/2/h_m", "g", "mm")} mm dépassent le
critère global (respectivement
{d.n(key, "controls/Ep121-h15-direct/diagnostics/energy_max_gap_rel_stored_over_path", "f3", "pct")} %
et {d.n(key, "controls/Ep121-h12p5-direct/diagnostics/energy_max_gap_rel_stored_over_path", "f3", "pct")} %),
tout en restant sous le critère avant pic. Un diagnostic non satisfait n'efface pas les
nombres du cas. Aucun ordre de convergence, aucune convergence spatiale, aucune majoration
d'erreur et aucune validation physique de rupture ne suivent de ces quatre niveaux.</p>
<p>Le niveau à h = {d.n(key, "numerical_sensitivity/changed_solver_isolated/0/changed_h_m", "g", "mm")} mm
est <strong>isolé</strong> : il provient d'un essai direct séparé avec le binaire solveur
{digest_prefix(d, key, "numerical_sensitivity/changed_solver_isolated/0/changed_solver_sha256")},
différent de celui des niveaux à solveur constant
{digest_prefix(d, key, "numerical_sensitivity/changed_solver_isolated/0/baseline_solver_sha256")}.
Son pic échantillonné de
{d.n(key, "controls/Ep121-h8-direct/predicted_peak_N", "f2")} N
({d.n(key, "controls/Ep121-h8-direct/relative_peak_error_interior", "f3", "pct")} % par rapport
au pic mesuré, ouverture
{d.n(key, "controls/Ep121-h8-direct/predicted_peak_cmod_m", "f2", "micro")} µm, RMS commun
{d.n(key, "controls/Ep121-h8-direct/common_domain_metrics/rms_N", "f2")} N) passe les
diagnostics hérités, mais il mêle changement de maillage et de binaire solveur. Par rapport
au niveau de référence, il diffère de
{d.n(key, "numerical_sensitivity/changed_solver_isolated/0/peak_force_difference_changed_minus_baseline_N", "f2")} N
({d.n(key, "numerical_sensitivity/changed_solver_isolated/0/peak_force_relative_difference", "f3", "pct")} %)
et le RMS commun de
{d.n(key, "numerical_sensitivity/changed_solver_isolated/0/common_domain_rms_difference_changed_minus_baseline_N", "f2")} N.
Il est exclu du tableau spatial à solveur constant et de ses plages, reste un essai unique
sans répétabilité, et ne démontre ni convergence ni validation expérimentale.</p>
<p>La grille de charge raffinée à
{d.n(key, "numerical_sensitivity/load_step/0/grids/1/n_steps")} pas, sur la même maille et le
même binaire que la grille à
{d.n(key, "numerical_sensitivity/load_step/0/grids/0/n_steps")} pas, déplace le pic de
{d.n(key, "numerical_sensitivity/load_step/0/peak_force_difference_refined_minus_baseline_N", "f3")} N
({d.n(key, "numerical_sensitivity/load_step/0/peak_force_relative_difference", "f3", "pct")} %),
l'ouverture au pic de
{d.n(key, "numerical_sensitivity/load_step/0/peak_cmod_difference_refined_minus_baseline_m", "f3", "micro")} µm,
la force finale de
{d.n(key, "numerical_sensitivity/load_step/0/final_force_difference_refined_minus_baseline_N", "f3")} N,
et le RMS commun passe de
{d.n(key, "numerical_sensitivity/load_step/0/grids/0/common_domain_rms_N", "f2")} N à
{d.n(key, "numerical_sensitivity/load_step/0/grids/1/common_domain_rms_N", "f2")} N.
C'est une sensibilité numérique à la grille de pas de charge, ni une répétabilité ni une
convergence en pas ou en maillage.</p>

<h3>Procédure de rejeu minimal</h3>
<p>Le lot distinct <code>python/studies/notched_beam/uncertainty/replay/</code>
{d.ref("uncertainty_replay_note")} rejoue uniquement le calcul hors ligne des indicateurs
depuis l'archive publique, le dépôt et l'extrait minimal versionné
<code>python/studies/notched_beam/uncertainty/replay/minimal_histories.json</code>
{d.ref("uncertainty_replay_minimal")} ; ce n'est pas une nouvelle résolution mécanique et
aucun historique n'est régénéré par le solveur. La commande vérifie l'empreinte de l'archive
<code>{d.s(key, "inputs/archive/sha256")}</code> et celle de l'extrait minimal, contrôle les
liens avec le manifeste de provenance {digest_prefix(d, key, "inputs/provenance_manifest_sha256")},
rejoue les validations et formules du parent sans les copier, puis exige l'identité exacte du
rapport recalculé avec <code>results.json</code> ; l'identité consignée dans le README de rejeu
vaut <code>report_identical_to_results_json: true</code>. L'extrait minimal ne contient ni
courbe expérimentale, ni échantillon, ni champ nodal, ni tableau de points ou de cellules, ni
chemin privé ; le pic observé de <code>Ep134</code> n'y est pas stocké et est reconstruit
depuis l'archive vérifiée, tandis que les paramètres de calage en dérivent, de sorte que
l'extrait n'est pas indépendant des expériences. Le mode brut
<code>python/studies/notched_beam/uncertainty/confrontation.py</code> demeure disponible avec
les dix sorties Catory complètes externes, non publiées ici ; le manifeste portable relie
chaque rôle logique à son empreinte <code>SHA-256</code> et à une empreinte de binaire
solveur déclarative pour ces dix fichiers, corroborée par les métadonnées conservées. Seul
l'agrégat <code>Ep121-h8-direct</code> versionné embarque ses propres empreintes de binaire et
d'entrée, contrôlées par le rejeu.</p>
<pre>python3 -I python/studies/notched_beam/uncertainty/replay/replay.py \\
  --archive /path/to/zenodo.24785838.zip</pre>
<p>Le rejeu n'utilise que l'archive publique, le dépôt et l'extrait minimal ; il ne lit aucun
des dix fichiers externes de Catory et ne dépend d'aucun chemin privé. La confrontation reste
hors ligne, non aveugle, sans extrapolation, sans seuil de précision prédictive et sans
validation expérimentale acquise ; les limites du rapport, dont la dispersion
interéprouvettes descriptive et l'isolement du niveau <code>h8</code>, restent explicites.</p>
<p class="ref">Références du lot : <code>python/studies/notched_beam/uncertainty/results.json</code>,
<code>python/studies/notched_beam/uncertainty/README.md</code>,
<code>python/studies/notched_beam/uncertainty/provenance.json</code>,
<code>python/studies/notched_beam/uncertainty/replay/README.md</code> et
<code>python/studies/notched_beam/uncertainty/replay/replay.py</code> {d.ref("uncertainty_replay")}.</p>
</section>"""


def h8_refinement(d):
    key1, key2, key3 = "h8_bisect1", "h8_bisect2", "h8_bisect3"
    b1, b2, b3 = d.data(key1), d.data(key2), d.data(key3)
    claim(isinstance(b1, dict) and b1.get("schema") == "h8_bisect1_offline_review_v1"
          and isinstance(b2, dict) and b2.get("schema") == "h8_bisect2_offline_review_v1"
          and isinstance(b3, dict) and b3.get("schema") == "h8_bisect3_refusal_v1",
          "les preuves compactes h8 sont reconnues")
    p1, p2 = b1["frozen_protocol_unchanged"], b2["frozen_protocol_unchanged"]
    claim(p1 == p2 and p1["thresholds_modified"] is False
          and p1["target_grid_resolution"] == 0.00625
          and p1["stability_relative_tolerance"] == 0.05
          and p1["convergence_relative_tolerance"] == 0.01,
          "le protocole h8 gelé reste inchangé")
    claim(b1["prefix_up_to_0_90"]["comparison_pass"] is True
          and b1["prefix_up_to_0_90"]["fraction_count"] == 18
          and b1["prefix_up_to_0_90"]["all_max_abs_differences_zero"] is True
          and b2["prefix_up_to_0_90"]["vs_reference_pass"] is True
          and b2["prefix_up_to_0_90"]["vs_reference_fraction_count"] == 18
          and b2["prefix_up_to_0_90"]["vs_reference_all_max_abs_differences_zero"] is True
          and b2["prefix_up_to_0_90"]["vs_bisect1_local_direct_exact_equal"] is True
          and b2["prefix_up_to_0_90"]["vs_bisect1_fraction_count"] == 18
          and b3["prefixes_up_to_0_90"]["bisect1_vs_reference"]["fraction_count"] == 18
          and b3["prefixes_up_to_0_90"]["bisect2_vs_reference"]["comparison_pass"] is True
          and b3["prefixes_up_to_0_90"]["bisect3_prefix_evaluated"] is False,
          "les préfixes h8 jusqu'à 0,90 sont exacts sur les seuls niveaux acceptés")

    drop1 = b1["energy_and_drop_checks"]["bisect_dominant_drop"]
    base_drop = b1["energy_and_drop_checks"]["baseline_dominant_drop"]
    base_final = b1["energy_and_drop_checks"]["baseline_final"]
    base_stored = base_final["elastic_J"] + base_final["fracture_J"]
    claim(math.isclose(base_final["work_gap_J"],
                       base_final["work_trapezoid_J"] - base_stored, rel_tol=1e-12)
          and math.isclose(base_final["gap_rel_stored"],
                           base_final["work_gap_J"] / base_stored, rel_tol=1e-12),
          "l'écart final de la grille de référence h8 reste cohérent")
    first1 = b1["successive_pair_reference_to_bisect1"]
    amp1 = first1["amplitude"]
    claim(drop1["before_fraction"] == 0.9 and drop1["after_fraction"] == 0.925
          and math.isclose(drop1["drop_N"], amp1["next_drop_N"], rel_tol=1e-12)
          and math.isclose(drop1["relative_drop"],
                           drop1["drop_N"] / drop1["before_force_N"], rel_tol=1e-12)
          and math.isclose(drop1["grid_resolution"], 0.025, abs_tol=1e-12)
          and drop1["inside_window"] is True
          and drop1["ambiguous"] is False
          and drop1["grid_resolution_within_target"] is False
          and math.isclose(base_drop["relative_drop"],
                           base_drop["drop_N"] / base_drop["before_force_N"], rel_tol=1e-12)
          and math.isclose(amp1["previous_drop_N"], base_drop["drop_N"], rel_tol=1e-12)
          and math.isclose(amp1["relative_difference"],
                           abs(amp1["previous_drop_N"] - amp1["next_drop_N"])
                           / amp1["previous_drop_N"], rel_tol=1e-12)
          and amp1["stability_pass"] is True and amp1["convergence_pass"] is False,
          "la chute principale de bisect-1 est locale, non ambiguë et trop large pour la cible")
    gap_fail1 = first1["stability_failing_fields"]["work_gap_J"]
    conv1 = first1["convergence_failing_fields"]
    verdict1 = b1["frozen_verdict"]
    claim(first1["bracket_nested"] is True and first1["stability_pass"] is False
          and first1["convergence_pass"] is False
          and gap_fail1["max_relative_difference"] > p1["stability_relative_tolerance"]
          and gap_fail1["max_relative_difference"] > p1["convergence_relative_tolerance"]
          and amp1["relative_difference"] > p1["convergence_relative_tolerance"]
          and amp1["relative_difference"] <= p1["stability_relative_tolerance"]
          and conv1["work_trapezoid_J"]["max_relative_difference"]
          > p1["convergence_relative_tolerance"]
          and conv1["work_trapezoid_J"]["max_relative_difference"]
          <= p1["stability_relative_tolerance"]
          and conv1["work_gap_J"]["max_relative_difference"]
          > p1["convergence_relative_tolerance"]
          and verdict1["global_pass"] is False and verdict1["localization_pass"] is False
          and verdict1["stability_pass"] is False and verdict1["convergence_pass"] is False
          and verdict1["definitive_global_criteria_failure"] is True
          and verdict1["thresholds_or_protocol_changed"] is False,
          "la paire initiale échoue définitivement les critères globaux h8")

    loc2 = b2["localization_only"]
    drop2 = loc2["dominant_drop"]
    claim(drop2["before_fraction"] == 0.9125 and drop2["after_fraction"] == 0.925
          and math.isclose(drop2["relative_drop"], drop2["drop_N"] / drop2["before_force_N"],
                           rel_tol=1e-12)
          and math.isclose(drop2["grid_resolution"], 0.0125, abs_tol=1e-12)
          and drop2["inside_window"] is True and drop2["ambiguous"] is False
          and drop2["grid_resolution_within_target"] is False
          and loc2["target_grid_resolution"] == p1["target_grid_resolution"]
          and loc2["target_reached"] is False and loc2["requires_bisect3_for_target"] is True
          and loc2["localization_pass_global"] is False
          and loc2["scope"] == "observe dominant drop only; no bisect-3 run",
          "la chute principale de bisect-2 reste trop large et la cible n'est pas atteinte")
    gaps2 = b2["work_balance_and_gaps"]
    evol = gaps2["gap_evolution"]
    fin1 = b1["energy_and_drop_checks"]["bisect_final"]
    fin2 = gaps2["bisect2_final"]
    claim(math.isclose(fin1["gap_rel_stored"], fin1["work_gap_J"] / fin1["stored_J"], rel_tol=1e-12)
          and math.isclose(fin2["gap_rel_stored"], fin2["work_gap_J"] / fin2["stored_J"],
                           rel_tol=1e-12)
          and math.isclose(evol["pair01_work_gap_J_max_relative_difference"],
                           gap_fail1["max_relative_difference"], rel_tol=1e-12)
          and math.isclose(evol["pair12_work_gap_J_max_relative_difference"],
                           b2["pair_bisect1_to_bisect2"]["work_gap_J_max_relative_difference"],
                           rel_tol=1e-12)
          and math.isclose(evol["final_gap_J_bisect1"], fin1["work_gap_J"], rel_tol=1e-12)
          and math.isclose(evol["final_gap_J_bisect2"], fin2["work_gap_J"], rel_tol=1e-12)
          and math.isclose(evol["final_gap_rel_stored_bisect1"], fin1["gap_rel_stored"],
                           rel_tol=1e-12)
          and math.isclose(evol["final_gap_rel_stored_bisect2"], fin2["gap_rel_stored"],
                           rel_tol=1e-12)
          and evol["final_gap_increases_J"] is True and evol["relative_pair_error_decreases"] is True
          and evol["monotonic_toward_zero"] is False
          and evol["extrapolation_to_zero_forbidden"] is True,
          "le bilan énergétique h8 n'est pas monotone vers zéro")
    pair12 = b2["pair_bisect1_to_bisect2"]
    pair12_amp = pair12["amplitude"]
    claim(pair12["work_gap_J_max_relative_difference"] > p2["stability_relative_tolerance"]
          and pair12["work_gap_J_max_relative_difference"]
          > p2["convergence_relative_tolerance"]
          and pair12["stability_pass"] is False and pair12["convergence_pass"] is False
          and math.isclose(pair12_amp["relative_difference"],
                           abs(amp1["next_drop_N"] - drop2["drop_N"])
                           / amp1["next_drop_N"], rel_tol=1e-12)
          and pair12_amp["relative_difference"] <= p2["convergence_relative_tolerance"]
          and pair12_amp["stability_pass"] is True
          and pair12_amp["convergence_pass"] is True,
          "la paire bisect-1 à bisect-2 échoue la stabilité de l'écart de travail")
    claim(b2["conclusion"]["global_frozen_criteria_failure"] is True
          and b2["conclusion"]["first_pair_failure_definitive"] is True
          and b2["conclusion"]["prefix_up_to_0_90_succeeded"] is True
          and b2["conclusion"]["target_reached"] is False
          and b2["conclusion"]["missing_bisect3"] is True
          and b2["conclusion"]["stability_or_convergence_or_validation_claimed"] is False
          and b2["conclusion"]["thresholds_or_protocol_modified"] is False,
          "le verdict global h8 reste en échec et sans revendication")

    m1 = b1["local_field_comparison"]["field_maxima"]["damage"]
    mx1 = b1["local_field_comparison"]["maxima"]
    m2r = b2["local_field_comparisons"]["bisect2_vs_reference"]["field_maxima"]["damage"]
    mx2r = b2["local_field_comparisons"]["bisect2_vs_reference"]["maxima"]
    m2b = b2["local_field_comparisons"]["bisect2_vs_bisect1"]["field_maxima"]["damage"]
    mx2b = b2["local_field_comparisons"]["bisect2_vs_bisect1"]["maxima"]
    claim(m1["direct"]["value"] == mx1["damage_direct_max_abs"]["value"]
          and m1["mirrored"]["value"] == mx1["damage_mirrored_max_abs"]["value"]
          and m2r["direct"]["value"] == mx2r["damage_direct_max_abs"]["value"]
          and m2r["mirrored"]["value"] == mx2r["damage_mirrored_max_abs"]["value"]
          and m2b["direct"]["value"] == mx2b["damage_direct_max_abs"]["value"]
          and m2b["mirrored"]["value"] == mx2b["damage_mirrored_max_abs"]["value"]
          and m1["direct"]["value"] > m1["mirrored"]["value"]
          and m2r["direct"]["value"] > m2r["mirrored"]["value"]
          and m2b["mirrored"]["value"] > m2b["direct"]["value"],
          "les comparaisons directes et miroir h8 conservent les valeurs brutes")

    run3 = b3["run_refusal"]
    diag3 = b3["failure_diagnostic"]
    scope3 = b3["failure_diagnostic_scope"]
    last3 = b3["last_accepted_localization"]
    claim(b3["outcome"] == "refused" and b3["proof_kind"] == "refusal_only"
          and b3["success_proof_written"] is False and b3["launch_count"] == 1
          and b3["no_retry"] is True
          and run3["solver_returncode"] == 1
          and run3["pilot_cli_refusal_exit_code"] == 2
          and run3["timed_out"] is False and run3["group_reaped"] is True
          and run3["stdout_empty"] is True and run3["stdout_size_bytes"] == 0
          and run3["simulation_sha256"] is None and run3["validation"] is None
          and run3["accepted"] is False and run3["accepted_steps"] == 0
          and run3["accepted_fields"] == [] and run3["no_accepted_case"] is True
          and run3["no_complete_summary"] is True,
          "le refus unique de bisect-3 ne fournit aucune sortie exploitable")
    claim(diag3["spectral_fraction"] == 1.0 and diag3["iteration"] == 50
          and diag3["newton_count"] == 50
          and math.isclose(diag3["residual_after_displacement_allowance"],
                           1.1690266600430535e-10, rel_tol=1e-12)
          and math.isclose(diag3["residual_before_displacement_allowance"],
                           3.4741692433809243e-10, rel_tol=1e-12)
          and diag3["mechanical_tolerance"] == 1e-10
          and diag3["tolerance_exceeded_after_displacement_allowance"] is True
          and diag3["residual_after_displacement_allowance"] > diag3["mechanical_tolerance"]
          and math.isclose(diag3["tolerance_excess_percent_after_displacement_allowance"],
                           (diag3["residual_after_displacement_allowance"]
                            / diag3["mechanical_tolerance"] - 1) * 100, rel_tol=1e-12)
          and diag3["newton_target_residual"] == 1e-11
          and math.isclose(diag3["residual_over_newton_target_factor"],
                           diag3["residual_after_displacement_allowance"]
                           / diag3["newton_target_residual"], rel_tol=1e-12)
          and diag3["residual_units"] == "dimensionless"
          and diag3["alternation_counter"]["used"] == 50
          and diag3["alternation_counter"]["limit"] == 500
          and diag3["newton_correction_cap"]["used"] == diag3["newton_count"] == 50
          and diag3["newton_correction_cap"]["limit"] == 50
          and diag3["alternation_and_newton_cap_distinct"] is True,
          "le refus Newton de bisect-3 reste cohérent")
    claim(scope3["planned_fraction_count"] == 27
          and scope3["preceding_planned_fraction_count"] == 26
          and scope3["preceding_fractions_inferred_from_code_path_only"] is True
          and scope3["verifiable_step_outputs_available"] is False
          and scope3["no_inference_from_refusal"] is True
          and {"rounding cause", "physical instability", "absence of equilibrium",
               "localization"} <= set(scope3["not_inferred"]),
          "seules les fractions antérieures déduites du code sont documentées")
    claim(last3["level"] == "bisect-2"
          and last3["dominant_drop"]["grid_resolution"] == drop2["grid_resolution"]
          and last3["target_grid_resolution"] == p1["target_grid_resolution"]
          and last3["target_reached"] is False and last3["target_00625_reached"] is False
          and last3["bisect3_interval"] is None and last3["bisect3_grid_resolution"] is None
          and b3["conclusion"]["bisect3_accepted"] is False
          and b3["conclusion"]["accepted_step_count_bisect3"] == 0
          and b3["conclusion"]["localization_updated"] is False
          and b3["conclusion"]["stability_convergence_validation_claimed"] is False
          and b3["conclusion"]["thresholds_or_protocol_modified"] is False
          and b3["conclusion"]["success_proof_fabricated"] is False,
          "aucune localisation à la cible n'est déduite du refus bisect-3")

    return f"""
<h3>Raffinement emboîté du pas de charge à huit millimètres</h3>
<p>À maillage <code>h = 8 mm</code> et binaire direct fixés, deux grilles emboîtées à
{d.n(key1, "local_field_comparison/candidate_step_count")} et
{d.n(key2, "local_field_comparisons/bisect2_vs_reference/candidate_step_count")} pas complètent la
grille de référence à
{d.n(key1, "local_field_comparison/reference_step_count")} pas
{d.ref(key1)} {d.ref(key2)}. Le préfixe jusqu'à
{d.n(key1, "energy_and_drop_checks/bisect_dominant_drop/before_fraction", "f2")} reste exact sur
{d.n(key1, "prefix_up_to_0_90/fraction_count")} fractions communes aux niveaux acceptés, avec des
différences nulles. La chute principale de <code>bisect-1</code> se situe entre les fractions
{d.n(key1, "energy_and_drop_checks/bisect_dominant_drop/before_fraction", "f2")} et
{d.n(key1, "energy_and_drop_checks/bisect_dominant_drop/after_fraction", "f3")} :
{d.n(key1, "energy_and_drop_checks/bisect_dominant_drop/drop_N", "f2")} N, soit
{d.n(key1, "energy_and_drop_checks/bisect_dominant_drop/relative_drop", "f2", "pct")}&nbsp;% de la
force précédente, contre
{d.n(key1, "energy_and_drop_checks/baseline_dominant_drop/drop_N", "f2")} N et
{d.n(key1, "energy_and_drop_checks/baseline_dominant_drop/relative_drop", "f2", "pct")}&nbsp;% pour
la grille de référence, avec un écart relatif d'amplitude entre paires de
{d.n(key1, "successive_pair_reference_to_bisect1/amplitude/relative_difference", "f3", "pct")}&nbsp;%,
sous le seuil de stabilité de
{d.n(key1, "frozen_protocol_unchanged/stability_relative_tolerance", "f0", "pct")}&nbsp;% mais
au-dessus du seuil de convergence de
{d.n(key1, "frozen_protocol_unchanged/convergence_relative_tolerance", "f0", "pct")}&nbsp;%.
La résolution de grille de cette chute vaut
{d.n(key1, "energy_and_drop_checks/bisect_dominant_drop/grid_resolution", "g")}, puis
{d.n(key2, "localization_only/dominant_drop/grid_resolution", "g")} pour <code>bisect-2</code>
({d.n(key2, "localization_only/dominant_drop/before_fraction", "g")} →
{d.n(key2, "localization_only/dominant_drop/after_fraction", "g")},
{d.n(key2, "localization_only/dominant_drop/drop_N", "f2")} N,
{d.n(key2, "localization_only/dominant_drop/relative_drop", "f2", "pct")}&nbsp;%), toujours
au-dessus de la cible {d.n(key1, "frozen_protocol_unchanged/target_grid_resolution", "g")}, non
atteinte et sans ambiguïté {d.ref("h8_bisect2_note")}.</p>
<p>Le bilan énergétique n'est pas monotone : l'écart final signé entre travail et énergies
stockées vaut
{d.n(key1, "energy_and_drop_checks/baseline_final/work_gap_J", "f3", "milli")} mJ
({d.n(key1, "energy_and_drop_checks/baseline_final/gap_rel_stored", "f3", "pct")}&nbsp;% de
l'énergie stockée) pour la grille de référence, puis
{d.n(key1, "energy_and_drop_checks/bisect_final/work_gap_J", "f3", "milli")} mJ
({d.n(key1, "energy_and_drop_checks/bisect_final/gap_rel_stored", "f3", "pct")}&nbsp;%) pour
<code>bisect-1</code> et remonte à
{d.n(key2, "work_balance_and_gaps/bisect2_final/work_gap_J", "f3", "milli")} mJ
({d.n(key2, "work_balance_and_gaps/bisect2_final/gap_rel_stored", "f3", "pct")}&nbsp;%) pour
<code>bisect-2</code>, tandis que l'erreur relative entre paires sur le gap de travail baisse de
{d.n(key2, "work_balance_and_gaps/gap_evolution/pair01_work_gap_J_max_relative_difference", "f3", "pct")}&nbsp;%
à {d.n(key2, "work_balance_and_gaps/gap_evolution/pair12_work_gap_J_max_relative_difference", "f3", "pct")}&nbsp;%.
Aucune extrapolation vers zéro n'est permise. Les seuils gelés distinguent la stabilité
({d.n(key1, "frozen_protocol_unchanged/stability_relative_tolerance", "f0", "pct")}&nbsp;%) de la
convergence ({d.n(key1, "frozen_protocol_unchanged/convergence_relative_tolerance", "f0", "pct")}&nbsp;%).
Dès la première paire <code>baseline</code> → <code>bisect-1</code>, l'amplitude
({d.n(key1, "successive_pair_reference_to_bisect1/amplitude/relative_difference", "f3", "pct")}&nbsp;%)
et le travail trapézoïdal
({d.n(key1, "successive_pair_reference_to_bisect1/convergence_failing_fields/work_trapezoid_J/max_relative_difference", "f3", "pct")}&nbsp;%)
passent la stabilité mais échouent la convergence, tandis que l'écart de travail
({d.n(key1, "successive_pair_reference_to_bisect1/stability_failing_fields/work_gap_J/max_relative_difference", "f3", "pct")}&nbsp;%)
échoue aux deux seuils. La paire <code>bisect-1</code> → <code>bisect-2</code> échoue encore sur
l'écart de travail
({d.n(key2, "pair_bisect1_to_bisect2/work_gap_J_max_relative_difference", "f3", "pct")}&nbsp;%,
au-dessus des deux seuils), tandis que son amplitude
({d.n(key2, "pair_bisect1_to_bisect2/amplitude/relative_difference", "f3", "pct")}&nbsp;%) passe les
deux seuils. Seule une observation de localisation est rapportée : aucune stabilité, convergence
spatiale, validation expérimentale ou structurelle n'est revendiquée et les seuils comme le
protocole restent inchangés.</p>
<p>Les comparaisons directes et par miroir <code>x → -x</code> contrôlent les bijections de nœuds
et d'éléments. Les forces et énergies communes restent proches : l'écart maximal de force sur les
fractions communes vaut
{d.n(key1, "local_field_comparison/maxima/force_direct_abs_difference_N/value", "f3")} N pour
<code>bisect-1</code> contre la référence,
{d.n(key2, "local_field_comparisons/bisect2_vs_reference/maxima/force_direct_abs_difference_N/value", "f3")} N
pour <code>bisect-2</code> contre la référence et
{d.n(key2, "local_field_comparisons/bisect2_vs_bisect1/maxima/force_direct_abs_difference_N/value", "f3")} N
pour <code>bisect-2</code> contre <code>bisect-1</code>. L'écart absolu maximal de dommage entre
calculs vaut
{d.n(key1, "local_field_comparison/field_maxima/damage/direct/value", "f4")} en comparaison directe
et {d.n(key1, "local_field_comparison/field_maxima/damage/mirrored/value", "f6")} après réflexion
miroir pour <code>bisect-1</code> contre la référence ; pour <code>bisect-2</code> contre la
référence, il vaut
{d.n(key2, "local_field_comparisons/bisect2_vs_reference/field_maxima/damage/direct/value", "f4")} en
direct et
{d.n(key2, "local_field_comparisons/bisect2_vs_reference/field_maxima/damage/mirrored/value", "f6")}
après miroir ; contre <code>bisect-1</code>, l'orientation s'inverse avec
{d.n(key2, "local_field_comparisons/bisect2_vs_bisect1/field_maxima/damage/direct/value", "f6")} en
direct et
{d.n(key2, "local_field_comparisons/bisect2_vs_bisect1/field_maxima/damage/mirrored/value", "f4")}
après miroir.</p>
<p>L'unique tentative <code>bisect-3</code>, sur
{d.n(key3, "failure_diagnostic_scope/planned_fraction_count")} fractions planifiées, est refusée par
le solveur avec le code {d.n(key3, "run_refusal/solver_returncode")}, distinct du code
{d.n(key3, "run_refusal/pilot_cli_refusal_exit_code")} du pilote : sortie standard vide
({d.n(key3, "run_refusal/stdout_size_bytes")} octet), sans simulation, pas accepté, champ accepté
ni localisation {d.ref(key3)} {d.ref("h8_bisect3_note")}. Ce refus unique ne laisse aucune sortie
exploitable. L'échec intervient à la fraction
{d.n(key3, "failure_diagnostic/spectral_fraction", "f1")}, itération
{d.n(key3, "failure_diagnostic/iteration")}, avec
{d.n(key3, "failure_diagnostic/newton_count")} corrections Newton, plafond Newton
{d.n(key3, "failure_diagnostic/newton_correction_cap/used")} sur
{d.n(key3, "failure_diagnostic/newton_correction_cap/limit")}, distinct du compteur d'alternance
{d.n(key3, "failure_diagnostic/alternation_counter/used")} sur
{d.n(key3, "failure_diagnostic/alternation_counter/limit")} : les
résidus sans dimension valent
{d.n(key3, "failure_diagnostic/residual_after_displacement_allowance", "s9")} après tolérance de
déplacement, au-dessus de la tolérance
{d.n(key3, "failure_diagnostic/mechanical_tolerance", "s1")} de
{d.n(key3, "failure_diagnostic/tolerance_excess_percent_after_displacement_allowance", "f1")}&nbsp;%,
pour une cible Newton de
{d.n(key3, "failure_diagnostic/newton_target_residual", "s1")} (facteur
{d.n(key3, "failure_diagnostic/residual_over_newton_target_factor", "f2")}) ; avant cette
tolérance il vaut
{d.n(key3, "failure_diagnostic/residual_before_displacement_allowance", "s9")}. Les
{d.n(key3, "failure_diagnostic_scope/preceding_planned_fraction_count")} fractions antérieures ne
sont déduites que du chemin de code, sans sortie vérifiable ; aucune cause d'arrondi, d'instabilité
physique, d'absence d'équilibre ni de localisation n'est inférée, aucune relance n'est autorisée, et
le dernier intervalle accepté reste celui de <code>bisect-2</code>
({d.n(key3, "last_accepted_localization/dominant_drop/before_fraction", "g")} →
{d.n(key3, "last_accepted_localization/dominant_drop/after_fraction", "g")} à
{d.n(key3, "last_accepted_localization/dominant_drop/grid_resolution", "g")}), la cible
{d.n(key3, "last_accepted_localization/target_grid_resolution", "g")} restant non atteinte
{d.ref("h8_refinement_readme")}.</p>"""


def tie2d_nonaffine(d):
    key = "tie2d_proof"
    raw = d.data(key)
    claim(isinstance(raw, dict) and raw.get("kind") == "tie2d_nonaffine_compact_spatial_proof"
          and raw.get("schema_version") == 1
          and raw.get("study", {}).get("passed") is True
          and raw.get("study", {}).get("failures") == 0,
          "la preuve compacte du tirant est reconnue")
    interp, crit = raw["interpretation"], raw["criteria"]
    claim(interp["convergence_order_proven"] is False
          and interp["elastic_only"] is True
          and interp["experimental_validation"] is False
          and "heterogeneity" in interp["nonaffinity_meaning"]
          and crit["nonaffinity_min"] == 1e-4
          and crit["affine_nonaffinity_max"] == 1e-7
          and crit["loads_m"] == [0.0, 4e-5]
          and crit["energy_decrease_min_J"] == 1e-8,
          "le tirant reste élastique, sans ordre de convergence ni validation")
    cases = raw["cases"]
    expected = ["trapezoid|L0", "trapezoid|L1", "trapezoid|L2",
                "rectangle|L0", "rectangle|L1", "rectangle|L2"]
    claim(isinstance(cases, list) and [c["key"] for c in cases] == expected
          and len(raw["study"]["pairs"]) == 6,
          "les six cas du tirant sont présents")
    traps = [c for c in cases if c["domain"] == "trapezoid"]
    rects = [c for c in cases if c["domain"] == "rectangle"]
    claim(len(traps) == 3 and len(rects) == 3, "trois maillages par domaine")
    for case in cases:
        ex = case["elasticity"]
        claim(case["passed"] is True and case["failures"] == 0
              and ex["all_steel_regime_elastic"] is True
              and ex["max_damage"] == 0.0 and ex["max_kappa"] == 0.0
              and ex["max_abs_steel_plastic_strain"] == 0.0
              and ex["max_abs_steel_alpha"] == 0.0
              and ex["max_abs_global_dissipation_J"] == 0.0
              and ex["max_abs_segment_dissipation_step_J"] == 0.0
              and ex["max_abs_steel_dissipation_density_J_m3"] == 0.0
              and ex["max_abs_steel_strain"] < ex["yield_strain"]
              and math.isclose(ex["yield_strain_fraction"],
                               ex["max_abs_steel_strain"] / ex["yield_strain"],
                               rel_tol=1e-12),
              f"{case['key']} : élasticité sans plasticité exercée")
        if case["domain"] == "trapezoid":
            claim(case["nonaffinity"] >= crit["nonaffinity_min"],
                  f"{case['key']} : non-affinité du trapèze au-dessus du seuil")
        else:
            claim(case["nonaffinity"] <= crit["affine_nonaffinity_max"],
                  f"{case['key']} : non-affinité du rectangle au-dessous du seuil")
    energy = raw["study"]["energies_J"]
    trap_e = [energy["trapezoid"][f"L{i}"] for i in range(3)]
    rect_e = [energy["rectangle"][f"L{i}"] for i in range(3)]
    claim(trap_e[0] > trap_e[1] > trap_e[2]
          and math.isclose(energy["trapezoid"]["total_decrease_L0_L2"],
                           trap_e[0] - trap_e[2], rel_tol=1e-12)
          and energy["trapezoid"]["total_decrease_L0_L2"] >= crit["energy_decrease_min_J"]
          and all(math.isclose(rect_e[0], value, rel_tol=1e-8, abs_tol=1e-9)
                  for value in rect_e),
          "les énergies du trapèze décroissent et celles du rectangle restent égales")
    pairs = raw["study"]["pairs"]
    claim(all(p["abs_difference_over_tolerance"] <= 1.0 for p in pairs)
          and math.isclose(raw["study"]["max_ratio"],
                           max(p["abs_difference_over_tolerance"] for p in pairs),
                           rel_tol=1e-12)
          and raw["study"]["max_ratio"] <= 1.0
          and all(case["max_ratio"] <= 1.0 for case in cases)
          and cases[1]["max_ratio"] == max(case["max_ratio"] for case in cases),
          "l'identité de Galerkin et les critères du tirant restent sous tolérance")
    rows = []
    for index, case in enumerate(cases):
        p = f"cases/{index}/"
        rows.append([
            f'<code>{d.s(key, p + "key")}</code>',
            f'{d.n(key, p + "geometry/nodes")} / {d.n(key, p + "geometry/triangles")} / '
            f'{d.n(key, p + "geometry/free_dofs")}',
            d.n(key, p + "stored_energy_J", "f9"),
            d.n(key, p + "nonaffinity", "s3"),
            d.n(key, p + "elasticity/max_abs_steel_strain", "s3"),
            d.n(key, p + "elasticity/yield_strain_fraction", "f2", "pct"),
        ])
    return f"""
<section id="tirant-non-affine"><h2>Tirant T3 armé : contrôle élastique non affine</h2>
<p>Un lot distinct, <code>reinforced/validation/tie2d_nonaffine/</code>, vérifie hors ligne un
tirant plan en béton élastique avec une barre d'acier droite et adhérente : trois maillages
emboîtés <code>L0</code>, <code>L1</code> et <code>L2</code> × deux domaines, un trapèze
spatialement non affine et un rectangle de contrôle affine, avec les deux chargements
{d.n(key, "criteria/loads_m/0", "f0", "micro")} et
{d.n(key, "criteria/loads_m/1", "f0", "micro")}&nbsp;µm, soit six cas réels. Le béton suit une
loi élastique linéaire en contraintes planes : le dommage nul est imposé par la loi élastique
(<code>damage = kappa = 0</code> par construction) et l'acier reste dans son domaine élastique ;
la plasticité n'est pas exercée et aucune dissipation n'est mesurée
{d.ref(key)} {d.ref("tie2d_results")}.</p>
<p>La non-affinité mesure ici l'hétérogénéité <strong>spatiale</strong> du champ de déformation
entre triangles, et non une erreur de calcul. Elle reste non nulle sur le trapèze à cause des
bords inclinés et nulle à l'arrondi près sur le rectangle affine ; cette acception spatiale ne
doit pas être confondue avec les recharges non affines où Newton échoue, mentionnées dans les
limites du module. Les maillages sont non tensoriels après subdivision,
l'adhérence est parfaite et les concentrations de contraintes aux extrémités de la barre et aux
bords inclinés ne sont pas résolues {d.ref("tie2d_readme")}.</p>
{table("Tirant T3 : six cas élastiques sur trois maillages et deux domaines",
       ["cas", "nœuds / T3 / DDL libres", "énergie stockée (J)", "non-affinité",
        "déformation acier max.", "fraction du seuil plastique (%)"],
       rows, d.ref(key))}
<p>Sur le trapèze, la non-affinité vaut de
{d.n(key, "cases/0/nonaffinity", "f4")} à {d.n(key, "cases/2/nonaffinity", "f4")}, au-dessus du
seuil {d.n(key, "criteria/nonaffinity_min", "s1")} ; sur le rectangle elle reste sous
{d.n(key, "criteria/affine_nonaffinity_max", "s1")}. L'énergie stockée du trapèze décroît de
{d.n(key, "study/energies_J/trapezoid/L0", "f9")} à
{d.n(key, "study/energies_J/trapezoid/L2", "f9")}&nbsp;J, pour une baisse totale de
{d.n(key, "study/energies_J/trapezoid/total_decrease_L0_L2", "s4")}&nbsp;J, tandis que celle du
rectangle reste égale à {d.n(key, "study/energies_J/rectangle/L0", "g")}&nbsp;J. L'identité de
Galerkin sur les maillages emboîtés reste sous tolérance, avec un écart maximal rapporté à la
tolérance de {d.n(key, "study/max_ratio", "s4")}. Le ratio maximal de critère vaut
{d.n(key, "cases/1/max_ratio", "f5")} et correspond à la déformation acier maximale de
{d.n(key, "cases/1/elasticity/max_abs_steel_strain", "s4")} pour un seuil de
{d.n(key, "cases/1/elasticity/yield_strain", "s3")}, soit
{d.n(key, "cases/1/elasticity/yield_strain_fraction", "f2", "pct")}&nbsp;% du seuil. Ces
constats vérifient l'équilibre, le travail, les énergies et la cohérence spatiale sur ces
maillages ; ils ne démontrent aucun ordre de convergence spatiale et ne constituent
ni une validation expérimentale ni une validation structurelle.</p>
</section>"""


PRIVATE_PATH_PATTERN = re.compile(r"\bphase\d+(?:_\w+)*\b", re.I)
INDIVIDUAL_ID_PATTERN = re.compile(r"\b[A-Z]{3}\d{1,2}(?:_\w+)*\b", re.I)
H1_BOUNDS = {"r_k_min": 0.0994, "r_k_max": 0.2304,
             "r_eps_min": -0.1872, "r_eps_max": -0.0904}
H3_BOUNDS = {"r_k_min": 0.1558, "r_k_max": 0.2233,
             "r_eps_min": -0.1826, "r_eps_max": -0.1348}
HIGH_SHRINKAGE_BOUNDS = {
    "conditions": 2, "r_k_min": -0.2964, "r_k_max": -0.2527,
    "r_eps_min": 0.3382, "r_eps_max": 0.4212,
    "load_10kn_fraction_of_pcr_min": 0.77,
    "load_10kn_fraction_of_pcr_max": 0.86,
}
LOW_SHRINKAGE_BOUNDS = {
    "conditions": 2, "r_k_min": -0.0177, "r_k_max": 0.0226,
}


def exploratory_studies(d):
    source_text = d.text("wu_public_source")
    aggregate_text = d.text("exploratory_aggregates")
    notice = d.text("exploratory_notice")
    notice_flat = re.sub(r"\s+", " ", notice)
    for label, text in (("source publique", source_text), ("agrégats dérivés", aggregate_text),
                        ("notice", notice)):
        claim(PRIVATE_PATH_PATTERN.search(text) is None
              and INDIVIDUAL_ID_PATTERN.search(text) is None,
              f"aucun chemin privé ni identifiant individuel dans la {label}")
        claim(re.search(r"\b[0-9a-f]{32,}\b", text) is None,
              f"aucune empreinte privée dans la {label}")
    source = d.data("wu_public_source")
    claim(isinstance(source, dict)
          and source.get("schema") == "public_bibliographic_source_v1"
          and source.get("kind") == "bibliographic_metadata_only"
          and set(source) == {"schema", "kind", "wu"},
          "la source publique Wu reste une notice bibliographique minuscule")
    wu_source = source["wu"]
    claim(set(wu_source) == {"author", "year", "title", "institution", "document", "doi",
                             "doi_url", "license", "scope", "third_party_tables_reproduced"}
          and wu_source["doi"] == "10.26190/unsworks/23066"
          and wu_source["year"] == 2010
          and "0→10 kN" in wu_source["scope"]
          and "10 kN→Pcr" in wu_source["scope"]
          and wu_source["third_party_tables_reproduced"] is False,
          "la notice publique Wu cite le DOI sans reproduire de tableau tiers")
    aggregates = d.data("exploratory_aggregates")
    claim(isinstance(aggregates, dict)
          and aggregates.get("schema") == "exploratory_derived_aggregates_v1"
          and aggregates.get("kind") == "original_derived_aggregates_only"
          and set(aggregates) == {"schema", "kind", "public_replay_available",
                                  "raw_report_published", "private_paths_or_fingerprints",
                                  "wu", "h8", "t3_nonaff_plast"}
          and aggregates["public_replay_available"] is False
          and aggregates["raw_report_published"] is False
          and aggregates["private_paths_or_fingerprints"] is False,
          "les agrégats dérivés restent séparés de la source publique")
    for phrase in ("aucune reproduction de tableau ou de données tierces",
                   "aucune reproductibilité publique de données absentes",
                   "Aucun chemin privé ni aucune empreinte privée",
                   "rétrospective, non aveugle et non indépendante",
                   "aucune validation expérimentale ou structurelle",
                   "aucune causalité",
                   "Le bilan énergie-travail du niveau h = 8 mm",
                   "conditionnel à H_R, H_D et à l'équilibre supposé",
                   "dissipation supplémentaire hors fissuration positive ou nulle",
                   "ne mesure pas de dissipation physique",
                   "décomposition travail quadrature/états est descriptive",
                   "Les refus historiques et le refus unique de bisect-3 restent conservés",
                   "supposée centrée par déduction géométrique",
                   "sous cette hypothèse",
                   "durée de la série à retrait élevé",
                   "vérification numérique uniquement dans les tolérances préenregistrées",
                   "aucun essai expérimental n'est comparé",
                   "ne démontre aucun ordre de convergence",
                   "Béton élastique sans fissuration et acier élastoplastique en adhérence parfaite",
                   "p_obs restant purement descriptif",
                   "maillage non tensoriel, concentrations aux extrémités de barre et bords inclinés non résolues",
                   "invariant exact exclu de la preuve spatiale",
                   "ΔE_total = ½ U ΔR_x",
                   "invariance au pas sous charge monotone sans décharge",
                   "un seuil plastique dans un pas ou un échec Newton pourrait produire FAIL ou NON_CONCLUANT sans prouver l'absence d'équilibre",
                   "Plafond du solveur à 256 nœuds",
                   "ne résout ni les refus et chutes Ep121/h8/first2, ni les refus Mazars gxy"):
        claim(phrase in notice_flat, "la notice conserve la limite : " + phrase)

    wu = aggregates["wu"]
    h1, h3, limits = wu["h1_0_10"], wu["h3_0_10"], wu["limits"]
    hs = wu["h1_10_pcr_high_shrinkage"]
    ls = wu["h1_10_pcr_low_shrinkage"]
    bound_keys = set(H1_BOUNDS)
    claim(set(wu) == {"conditions", "specimens_per_condition", "reference_formulations",
                      "h1_0_10", "h3_0_10", "h1_10_pcr_high_shrinkage",
                      "h1_10_pcr_low_shrinkage", "h3_intervals",
                      "h3_10_pcr_invariant", "h2_identical_to_h1", "averaging",
                      "calibration", "experimental_threshold", "retrospective",
                      "blind", "independent", "validation", "causality", "limits"}
          and set(h1) == bound_keys and set(h3) == bound_keys
          and set(hs) == set(HIGH_SHRINKAGE_BOUNDS)
          and set(ls) == set(LOW_SHRINKAGE_BOUNDS)
          and set(limits) == {"repetitions", "uncertainties_documented", "values_rounded",
                              "zero_resolution_documented",
                              "origin_equation_a1_computed_not_lvdt",
                              "origin_tabulated_mismatch_conditions", "poisson_measured",
                              "prism_length_m", "gauge_length_m",
                              "outside_gauge_each_end_m",
                              "gauge_centering_deduced_from_geometry",
                              "gauge_centering_instrumentally_confirmed",
                              "transfer_length_min_m", "transfer_length_max_m",
                              "elastic_concrete_no_shrinkage_creep_damage",
                              "perfect_bond_no_slip", "single_straight_bar"},
          "les agrégats Wu gardent une liste fermée de clés")
    claim(all(h1[key] == value for key, value in H1_BOUNDS.items())
          and all(h3[key] == value for key, value in H3_BOUNDS.items())
          and all(hs[key] == value for key, value in HIGH_SHRINKAGE_BOUNDS.items())
          and all(ls[key] == value for key, value in LOW_SHRINKAGE_BOUNDS.items()),
          "les huit bornes H1/H3 et les bornes des séries à retrait élevé et faible restent figées")
    claim(wu["conditions"] == 4 and wu["specimens_per_condition"] == 1
          and wu["reference_formulations"] == 2
          and h1["r_k_min"] > 0 and h1["r_k_max"] > h1["r_k_min"]
          and h1["r_eps_min"] < h1["r_eps_max"] < 0
          and h3["r_k_min"] > 0 and h3["r_k_max"] > h3["r_k_min"]
          and h3["r_eps_min"] < h3["r_eps_max"] < 0
          and h3["r_k_min"] > h1["r_k_min"] and h3["r_k_max"] < h1["r_k_max"]
          and (h3["r_eps_max"] - h3["r_eps_min"]) < (h1["r_eps_max"] - h1["r_eps_min"])
          and hs["conditions"] == 2
          and h1["r_k_min"] > 0 and hs["r_k_max"] < 0
          and hs["r_k_min"] < hs["r_k_max"] < 0
          and 0 < hs["r_eps_min"] < hs["r_eps_max"]
          and 0 < hs["load_10kn_fraction_of_pcr_min"]
          < hs["load_10kn_fraction_of_pcr_max"] < 1
          and ls["conditions"] == 2 and ls["r_k_min"] < 0 < ls["r_k_max"]
          and wu["h3_intervals"] == ["0→10", "0→Pcr"]
          and wu["h3_10_pcr_invariant"] is True
          and wu["h2_identical_to_h1"] is True
          and wu["averaging"] is False and wu["calibration"] is False
          and wu["experimental_threshold"] is False
          and wu["retrospective"] is True and wu["blind"] is False
          and wu["independent"] is False
          and wu["validation"] is False and wu["causality"] is False,
          "la confrontation Wu reste signée, rétrospective et non validante")
    claim(limits["repetitions"] == 0 and limits["uncertainties_documented"] is False
          and limits["values_rounded"] is True
          and limits["zero_resolution_documented"] is False
          and limits["origin_equation_a1_computed_not_lvdt"] is True
          and limits["origin_tabulated_mismatch_conditions"] == 2
          and limits["poisson_measured"] is False
          and math.isclose(limits["prism_length_m"] - limits["gauge_length_m"],
                           2 * limits["outside_gauge_each_end_m"], rel_tol=1e-12)
          and math.isclose(limits["gauge_length_m"], 0.9)
          and limits["gauge_centering_deduced_from_geometry"] is True
          and limits["gauge_centering_instrumentally_confirmed"] is False
          and limits["transfer_length_min_m"] < limits["transfer_length_max_m"]
          and limits["elastic_concrete_no_shrinkage_creep_damage"] is True
          and limits["perfect_bond_no_slip"] is True
          and limits["single_straight_bar"] is True,
          "les limites et incertitudes Wu restent déclarées")

    h8 = aggregates["h8"]
    work = h8["work_J"]
    intervals = h8["intervals"]
    claim(set(h8) == {"window_min", "window_max", "substeps_total", "substeps_bisect1",
                      "substeps_bisect2", "energy_recomposition_states", "reaction_controls",
                      "energy_recomposition_all_pass", "reaction_controls_all_pass",
                      "closed_platens", "open_platens", "all_coherent",
                      "incompatible_count", "indeterminate_count", "min_M_J", "min_B_J",
                      "min_margin_M_minus_B_J", "negative_delta_e_steps",
                      "negative_gap_trap_steps", "intermediate_points_checked",
                      "intermediate_exceedances", "work_J", "intervals", "conditional_on",
                      "hr_observable_from_stdout", "hd_observable_from_stdout",
                      "sensitivity_is_error_bound", "physical_dissipation_measured",
                      "stability_proven", "convergence_proven", "causality_inferred",
                      "validation", "gap_control_applied", "historical_bisect3_refused",
                      "historical_refusal_retained", "public_raw_data_available"}
          and set(work) == {"bisect1", "bisect2_restricted", "bisect2_complete",
                            "total_difference", "quadrature_difference",
                            "states_difference"}
          and len(intervals) == 3
          and all(set(item) == {"bounds", "base", "restreint", "complet", "quadrature",
                                "etats", "total"} for item in intervals),
          "les agrégats énergie-travail gardent une liste fermée de clés")
    claim(h8["window_min"] == 0.9 and h8["window_max"] == 1.0
          and h8["substeps_total"] == 8
          and h8["substeps_bisect1"] + h8["substeps_bisect2"] == h8["substeps_total"]
          and h8["energy_recomposition_states"] == 10 and h8["reaction_controls"] == 10
          and h8["energy_recomposition_all_pass"] is True
          and h8["reaction_controls_all_pass"] is True
          and h8["closed_platens"] == 7 and h8["open_platens"] == 0
          and h8["all_coherent"] is True and h8["incompatible_count"] == 0
          and h8["indeterminate_count"] == 0
          and h8["min_M_J"] > 0 and h8["min_B_J"] > 0
          and h8["min_margin_M_minus_B_J"] > 0
          and math.isclose(h8["min_margin_M_minus_B_J"], h8["min_M_J"], rel_tol=1e-12)
          and h8["negative_delta_e_steps"] == 1
          and h8["negative_gap_trap_steps"] == 2
          and h8["intermediate_points_checked"] == 2
          and h8["intermediate_exceedances"] == 0,
          "le bilan énergie-travail du niveau h = 8 mm reste cohérent dans sa fenêtre conditionnelle")
    claim(math.isclose(work["total_difference"],
                       work["bisect2_complete"] - work["bisect1"],
                       rel_tol=1e-4, abs_tol=1e-10)
          and math.isclose(work["total_difference"],
                           work["quadrature_difference"] + work["states_difference"],
                           rel_tol=1e-4, abs_tol=1e-10)
          and math.isclose(work["quadrature_difference"],
                           work["bisect2_complete"] - work["bisect2_restricted"],
                           rel_tol=1e-4, abs_tol=1e-10)
          and math.isclose(work["states_difference"],
                           work["bisect2_restricted"] - work["bisect1"],
                           rel_tol=1e-4, abs_tol=1e-10)
          and work["quadrature_difference"] > 0 and work["states_difference"] > 0
          and len(intervals) == 3,
          "la décomposition travail quadrature/états reste une identité arithmétique descriptive")
    for index, item in enumerate(intervals):
        claim(math.isclose(item["quadrature"], item["complet"] - item["restreint"],
                           rel_tol=1e-4, abs_tol=1e-10)
              and math.isclose(item["etats"], item["restreint"] - item["base"],
                               rel_tol=1e-4, abs_tol=1e-10)
              and math.isclose(item["total"], item["complet"] - item["base"],
                               rel_tol=1e-4, abs_tol=1e-10)
              and math.isclose(item["total"], item["quadrature"] + item["etats"],
                               rel_tol=1e-4, abs_tol=1e-10),
              f"décomposition travail cohérente sur l'intervalle {index}")
    claim(math.isclose(sum(item["base"] for item in intervals), work["bisect1"],
                       rel_tol=1e-4, abs_tol=1e-10)
          and math.isclose(sum(item["restreint"] for item in intervals),
                           work["bisect2_restricted"], rel_tol=1e-4, abs_tol=1e-10)
          and math.isclose(sum(item["complet"] for item in intervals),
                           work["bisect2_complete"], rel_tol=1e-4, abs_tol=1e-10)
          and math.isclose(sum(item["quadrature"] for item in intervals),
                           work["quadrature_difference"], rel_tol=1e-4, abs_tol=1e-10)
          and math.isclose(sum(item["etats"] for item in intervals),
                           work["states_difference"], rel_tol=1e-4, abs_tol=1e-10)
          and math.isclose(sum(item["total"] for item in intervals),
                           work["total_difference"], rel_tol=1e-4, abs_tol=1e-10),
          "les sommes par intervalle redonnent les totaux de décomposition")
    claim(intervals[0]["quadrature"] > 0 and intervals[1]["quadrature"] < 0
          and intervals[2]["quadrature"] == 0
          and intervals[2]["restreint"] == intervals[2]["complet"]
          and intervals[0]["bounds"] == "0,90→0,925"
          and intervals[1]["bounds"] == "0,925→0,95"
          and intervals[2]["bounds"] == "0,95→1,0"
          and intervals[0]["quadrature"] > intervals[0]["etats"],
          "la quadrature domine sur l'intervalle qui contient la baisse de force, puis devient négative et s'annule")
    claim(set(h8["conditional_on"]) == {"H_R", "H_D", "equilibrium_supposed"}
          and h8["hr_observable_from_stdout"] is False
          and h8["hd_observable_from_stdout"] is False
          and h8["sensitivity_is_error_bound"] is False
          and h8["physical_dissipation_measured"] is False
          and h8["stability_proven"] is False and h8["convergence_proven"] is False
          and h8["causality_inferred"] is False and h8["validation"] is False
          and h8["gap_control_applied"] is False
          and h8["historical_bisect3_refused"] is True
          and h8["historical_refusal_retained"] is True
          and h8["public_raw_data_available"] is False,
          "les statuts du niveau h = 8 mm restent conditionnels, sans validation ni causalité")

    b1, b2, b3 = d.data("h8_bisect1"), d.data("h8_bisect2"), d.data("h8_bisect3")
    drop1 = b1["energy_and_drop_checks"]["bisect_dominant_drop"]
    drop2 = b2["localization_only"]["dominant_drop"]
    first = b1["successive_pair_reference_to_bisect1"]
    verdict1 = b1["frozen_verdict"]
    pair12 = b2["pair_bisect1_to_bisect2"]
    refused = b3["run_refusal"]
    last3 = b3["last_accepted_localization"]
    claim(drop1["before_fraction"] == 0.9 and drop1["after_fraction"] == 0.925
          and drop2["before_fraction"] == 0.9125 and drop2["after_fraction"] == 0.925
          and drop2["grid_resolution"] == 0.0125
          and drop2["grid_resolution_within_target"] is False
          and b2["localization_only"]["target_grid_resolution"] == 0.00625
          and b2["localization_only"]["target_reached"] is False
          and first["amplitude"]["relative_difference"] > 0.01
          and first["amplitude"]["relative_difference"] <= 0.05
          and first["stability_failing_fields"]["work_gap_J"]["max_relative_difference"] > 0.05
          and first["convergence_failing_fields"]["work_trapezoid_J"]["max_relative_difference"] > 0.01
          and verdict1["global_pass"] is False and verdict1["stability_pass"] is False
          and verdict1["convergence_pass"] is False
          and verdict1["definitive_global_criteria_failure"] is True
          and pair12["work_gap_J_max_relative_difference"] > 0.05
          and pair12["amplitude"]["relative_difference"] <= 0.01
          and pair12["amplitude"]["stability_pass"] is True
          and pair12["amplitude"]["convergence_pass"] is True
          and drop2["before_fraction"] >= 0.9 and drop2["after_fraction"] <= 0.925,
          "les bornes du décrochage et les critères échoués du niveau h = 8 mm restent conservés")
    claim(b3["outcome"] == "refused" and b3["no_retry"] is True
          and refused["solver_returncode"] == 1
          and refused["pilot_cli_refusal_exit_code"] == 2
          and refused["stdout_size_bytes"] == 0
          and refused["accepted"] is False and refused["accepted_steps"] == 0
          and last3["level"] == "bisect-2"
          and last3["target_reached"] is False
          and last3["bisect3_interval"] is None,
          "le refus unique de bisect-3 et l'absence de relance restent conservés")

    t3 = aggregates["t3_nonaff_plast"]
    t3_cases = t3["cases"]
    t3_rect = t3["rectangle_analytic"]
    t3_s225 = t3["spatial_225mm"]
    t3_s300 = t3["spatial_300mm"]
    t3_step = t3["step_invariance_L1"]
    t3_quad = t3["quadrature"]
    t3_lim = t3["limits"]
    claim(set(t3) == {"campaign", "verdict", "cases_total", "cases_completed", "refusals",
                      "inconclusive", "cumulative_steps", "solver_max_nodes", "wall_time_s",
                      "concrete_dissipation_max_J", "concrete_dissipation_tol_J",
                      "max_residual_N", "residual_tol_N", "u_int_mm", "u_final_mm",
                      "as_l_fy_J", "cases", "rectangle_analytic", "spatial_225mm",
                      "spatial_300mm", "step_invariance_L1", "quadrature", "limits"}
          and len(t3_cases) == 6
          and all(set(item) == {"id", "domain", "level", "grid", "steps", "nodes",
                                "t3_elements", "bar_segments", "dofs", "wall_s",
                                "newton_total", "newton_min", "newton_max",
                                "max_residual_N", "r_x_N", "e_total_J", "d_steel_cum_J",
                                "eps_p_avg", "non_aff"} for item in t3_cases)
          and set(t3_rect) == {"case_id", "w_exact_J", "e_plus_d_J", "energy_diff_J",
                               "energy_tol_J", "r_x_exact_N", "r_x_diff_N", "r_x_tol_N",
                               "max_abs_du_x_m", "max_abs_du_y_m", "non_aff", "non_aff_tol",
                               "trapezoid_non_aff_min", "trapezoid_non_aff_floor"}
          and set(t3_s225) == {"displacement_mm", "status", "decisive", "abs_tol",
                               "decay_factor", "plastic_segments", "total_segments",
                               "transition_documented", "exception_used", "observables"}
          and set(t3_s300) == {"displacement_mm", "status", "decisive",
                               "plastic_family_excluded", "plastic_identity_diff_J",
                               "plastic_identity_tol_J", "e_total_rx_linked", "half_u_m",
                               "delta_r_x_L1_L0_N", "delta_r_x_L2_L0_N",
                               "delta_e_total_L1_L0_J", "delta_e_total_L2_L0_J",
                               "observables"}
          and set(t3_step) == {"status", "grids", "tol", "max_delta_inv",
                               "monotone_no_unloading", "observables"}
          and set(t3_quad) == {"status", "bound", "common_scale_L1_J", "max_grid_diff_L1",
                               "gap_is_physical_dissipation", "l1_sequence", "cases"}
          and set(t3_lim) == {"numerical_verification_only", "experimental_validation",
                              "convergence_order_proven", "p_obs_descriptive_only",
                              "elastic_concrete_no_cracking",
                              "elastoplastic_steel_perfect_bond", "single_straight_bar",
                              "concrete_stresses_checked",
                              "step_invariance_monotone_no_unloading",
                              "step_convergence_proven", "plastic_family_excluded_at_3mm",
                              "resolves_ep121_h8_first2", "resolves_mazars_gxy",
                              "public_raw_data_available"},
          "les agrégats T3-NONAFF-PLAST gardent une liste fermée de clés")
    claim(t3["campaign"] == "T3-NONAFF-PLAST" and t3["verdict"] == "PASS"
          and t3["cases_total"] == 6 and t3["cases_completed"] == 6
          and t3["refusals"] == 0 and t3["inconclusive"] == 0
          and t3["cumulative_steps"] == 80 and t3["solver_max_nodes"] == 256
          and t3["concrete_dissipation_max_J"] == 0.0
          and t3["concrete_dissipation_max_J"] <= t3["concrete_dissipation_tol_J"]
          and t3["max_residual_N"] <= t3["residual_tol_N"]
          and t3["u_int_mm"] == 2.25 and t3["u_final_mm"] == 3.0
          and [item["id"] for item in t3_cases] == [
              "R-L1-G1", "T-L0-G1", "T-L1-G1", "T-L2-G1", "T-L1-G2", "T-L1-G4"]
          and sum(item["steps"] for item in t3_cases) == t3["cumulative_steps"]
          and max(item["nodes"] for item in t3_cases) <= t3["solver_max_nodes"]
          and math.isclose(max(item["max_residual_N"] for item in t3_cases),
                           t3["max_residual_N"], rel_tol=1e-12)
          and all(item["newton_min"] <= item["newton_max"]
                  and item["newton_total"] >= item["steps"] * item["newton_min"]
                  and math.isclose(item["d_steel_cum_J"],
                                   t3["as_l_fy_J"] * item["eps_p_avg"], rel_tol=1e-6)
                  for item in t3_cases),
          "les six cas T3-NONAFF-PLAST restent complets et cohérents")
    r_case = t3_cases[0]
    t3_cases_by_id = {item["id"]: item for item in t3_cases}
    claim(t3_rect["case_id"] == "R-L1-G1"
          and t3_rect["energy_diff_J"] == 0.0
          and t3_rect["energy_diff_J"] <= t3_rect["energy_tol_J"]
          and math.isclose(t3_rect["w_exact_J"], t3_rect["e_plus_d_J"], abs_tol=1e-12)
          and math.isclose(t3_rect["e_plus_d_J"],
                           r_case["e_total_J"] + r_case["d_steel_cum_J"], abs_tol=1e-5)
          and t3_rect["r_x_diff_N"] == 0.0
          and t3_rect["r_x_diff_N"] <= t3_rect["r_x_tol_N"]
          and math.isclose(t3_rect["r_x_exact_N"], r_case["r_x_N"], abs_tol=1e-6)
          and t3_rect["non_aff"] == r_case["non_aff"]
          and t3_rect["non_aff"] <= t3_rect["non_aff_tol"]
          and t3_rect["trapezoid_non_aff_min"] >= t3_rect["trapezoid_non_aff_floor"],
          "le contrôle analytique rectangle R-L1-G1 reste vérifié dans ses tolérances")
    obs_keys = {"name", "d01", "d12", "ratio", "decay_threshold",
                "decay_margin", "abs_margin", "p_obs"}
    claim(t3_s225["displacement_mm"] == 2.25
          and t3_s225["status"] == "ACCORD_SPATIAL_DANS_TOLERANCE"
          and t3_s225["decisive"] is True
          and t3_s225["abs_tol"] == 1e-2 and t3_s225["decay_factor"] == 0.65
          and t3_s225["plastic_segments"] == {"L0": 10, "L1": 20, "L2": 40}
          and t3_s225["total_segments"] == {"L0": 12, "L1": 24, "L2": 48}
          and t3_s225["transition_documented"] is True
          and t3_s225["exception_used"] is False
          and [item["name"] for item in t3_s225["observables"]] == [
              "R_x", "E_total", "Famille plastique (eps_p_avg)", "non_aff"],
          "le niveau spatial décisif à 2,25 mm reste conforme au protocole")
    claim(t3_s300["displacement_mm"] == 3.0
          and t3_s300["status"] == "ACCORD_SPATIAL_DANS_TOLERANCE"
          and t3_s300["decisive"] is False
          and t3_s300["plastic_family_excluded"] is True
          and t3_s300["plastic_identity_diff_J"] <= t3_s300["plastic_identity_tol_J"]
          and t3_s300["e_total_rx_linked"] is True
          and math.isclose(t3_s300["half_u_m"], 0.0015, abs_tol=1e-12)
          and math.isclose(t3_s300["delta_e_total_L1_L0_J"],
                           t3_s300["half_u_m"] * t3_s300["delta_r_x_L1_L0_N"], abs_tol=1e-6)
          and math.isclose(t3_s300["delta_e_total_L2_L0_J"],
                           t3_s300["half_u_m"] * t3_s300["delta_r_x_L2_L0_N"], abs_tol=1e-6)
          and math.isclose(t3_s300["delta_r_x_L1_L0_N"],
                           t3_cases_by_id["T-L1-G1"]["r_x_N"] - t3_cases_by_id["T-L0-G1"]["r_x_N"],
                           abs_tol=1e-5)
          and math.isclose(t3_s300["delta_r_x_L2_L0_N"],
                           t3_cases_by_id["T-L2-G1"]["r_x_N"] - t3_cases_by_id["T-L0-G1"]["r_x_N"],
                           abs_tol=1e-5)
          and math.isclose(t3_s300["delta_e_total_L1_L0_J"],
                           t3_cases_by_id["T-L1-G1"]["e_total_J"] - t3_cases_by_id["T-L0-G1"]["e_total_J"],
                           abs_tol=1e-5)
          and math.isclose(t3_s300["delta_e_total_L2_L0_J"],
                           t3_cases_by_id["T-L2-G1"]["e_total_J"] - t3_cases_by_id["T-L0-G1"]["e_total_J"],
                           abs_tol=1e-5)
          and [item["name"] for item in t3_s300["observables"]] == [
              "R_x", "E_total", "non_aff"],
          "le niveau complémentaire à 3,0 mm exclut la famille plastique et vérifie ΔE_total = ½ U ΔR_x")
    for level_label, level_block in (("2,25 mm", t3_s225), ("3,0 mm", t3_s300)):
        for obs in level_block["observables"]:
            claim(set(obs) == obs_keys
                  and obs["d12"] <= t3_s225["abs_tol"]
                  and obs["d12"] <= obs["decay_threshold"]
                  and obs["decay_margin"] > 0 and obs["abs_margin"] > 0
                  and math.isclose(obs["ratio"], obs["d12"] / obs["d01"], abs_tol=1e-3)
                  and math.isclose(obs["decay_threshold"],
                                   t3_s225["decay_factor"] * obs["d01"], rel_tol=2e-3)
                  and math.isclose(obs["decay_margin"],
                                   obs["decay_threshold"] - obs["d12"], rel_tol=2e-3)
                  and math.isclose(obs["abs_margin"],
                                   t3_s225["abs_tol"] - obs["d12"], rel_tol=2e-3)
                  and math.isclose(obs["p_obs"],
                                   math.log2(obs["d01"] / obs["d12"]), abs_tol=2e-3),
                  f"critères spatiaux cohérents à {level_label} pour {obs['name']}")
    claim(t3_step["status"] == "INVARIANT_AU_PAS_DANS_LA_TOLERANCE"
          and t3_step["grids"] == ["G1", "G2", "G4"]
          and t3_step["tol"] == 1e-6
          and t3_step["monotone_no_unloading"] is True
          and len(t3_step["observables"]) == 4
          and all(set(item) == {"name", "delta_225mm", "delta_300mm"}
                  and 0.0 <= item["delta_225mm"] <= t3_step["tol"]
                  and 0.0 <= item["delta_300mm"] <= t3_step["tol"]
                  for item in t3_step["observables"])
          and math.isclose(
              max(max(item["delta_225mm"], item["delta_300mm"])
                  for item in t3_step["observables"]),
              t3_step["max_delta_inv"], rel_tol=1e-12)
          and t3_step["max_delta_inv"] <= t3_step["tol"],
          "l'invariance au pas L1 reste dans la tolérance préenregistrée")
    l1_seq = t3_quad["l1_sequence"]
    claim(t3_quad["status"] == "BORNE_QUADRATURE_RESPECTEE"
          and t3_quad["bound"] == 1e-2
          and t3_quad["gap_is_physical_dissipation"] is False
          and [item["grid"] for item in l1_seq] == ["G1", "G2", "G4"]
          and all(set(item) == {"grid", "w_trap_J", "gap_J", "w_trap_over_s_e",
                                "gap_over_s_e", "abs_gap_over_s_e", "margin"}
                  and math.isclose(item["gap_J"],
                                   item["w_trap_J"] - t3_quad["common_scale_L1_J"],
                                   abs_tol=1e-6)
                  and math.isclose(item["w_trap_over_s_e"],
                                   item["w_trap_J"] / t3_quad["common_scale_L1_J"],
                                   rel_tol=1e-9)
                  and math.isclose(item["gap_over_s_e"],
                                   item["gap_J"] / t3_quad["common_scale_L1_J"],
                                   rel_tol=2e-3)
                  and math.isclose(item["abs_gap_over_s_e"],
                                   abs(item["gap_J"]) / t3_quad["common_scale_L1_J"],
                                   rel_tol=2e-3)
                  and item["abs_gap_over_s_e"] <= t3_quad["bound"]
                  and math.isclose(item["margin"],
                                   t3_quad["bound"] - item["abs_gap_over_s_e"],
                                   rel_tol=2e-3)
                  for item in l1_seq)
          and l1_seq[0]["abs_gap_over_s_e"] > l1_seq[1]["abs_gap_over_s_e"]
          > l1_seq[2]["abs_gap_over_s_e"]
          and math.isclose(t3_quad["max_grid_diff_L1"],
                           abs(l1_seq[2]["gap_over_s_e"] - l1_seq[0]["gap_over_s_e"]),
                           rel_tol=1e-3)
          and len(t3_quad["cases"]) == 6
          and all(set(item) == {"id", "e_plus_d_J", "w_trap_J", "gap_J",
                                "abs_gap_over_s_e", "margin"}
                  and item["id"] in t3_cases_by_id
                  and math.isclose(
                      item["e_plus_d_J"],
                      t3_cases_by_id[item["id"]]["e_total_J"]
                      + t3_cases_by_id[item["id"]]["d_steel_cum_J"],
                      abs_tol=1e-5)
                  and math.isclose(item["gap_J"], item["w_trap_J"] - item["e_plus_d_J"],
                                   abs_tol=1e-6)
                  and math.isclose(item["abs_gap_over_s_e"],
                                   abs(item["gap_J"]) / item["e_plus_d_J"],
                                   rel_tol=2e-3)
                  and item["abs_gap_over_s_e"] <= t3_quad["bound"]
                  and math.isclose(item["margin"],
                                   t3_quad["bound"] - item["abs_gap_over_s_e"],
                                   rel_tol=2e-3)
                  for item in t3_quad["cases"]),
          "le diagnostic de quadrature T3-NONAFF-PLAST respecte sa borne")
    claim(t3_lim["numerical_verification_only"] is True
          and t3_lim["experimental_validation"] is False
          and t3_lim["convergence_order_proven"] is False
          and t3_lim["p_obs_descriptive_only"] is True
          and t3_lim["elastic_concrete_no_cracking"] is True
          and t3_lim["elastoplastic_steel_perfect_bond"] is True
          and t3_lim["single_straight_bar"] is True
          and t3_lim["concrete_stresses_checked"] is False
          and t3_lim["step_invariance_monotone_no_unloading"] is True
          and t3_lim["step_convergence_proven"] is False
          and t3_lim["plastic_family_excluded_at_3mm"] is True
          and t3_lim["resolves_ep121_h8_first2"] is False
          and t3_lim["resolves_mazars_gxy"] is False
          and t3_lim["public_raw_data_available"] is False,
          "les limites T3-NONAFF-PLAST restent déclarées sans sur-revendication")

    t3_case_rows = []
    for index in range(6):
        p = f"t3_nonaff_plast/cases/{index}/"
        t3_case_rows.append([
            f'<code>{d.s("exploratory_aggregates", p + "id")}</code>',
            f'{d.s("exploratory_aggregates", p + "domain")} / '
            f'<code>{d.s("exploratory_aggregates", p + "level")}</code> / '
            f'<code>{d.s("exploratory_aggregates", p + "grid")}</code>',
            d.n("exploratory_aggregates", p + "steps"),
            f'{d.n("exploratory_aggregates", p + "nodes")} / '
            f'{d.n("exploratory_aggregates", p + "t3_elements")} / '
            f'{d.n("exploratory_aggregates", p + "bar_segments")} / '
            f'{d.n("exploratory_aggregates", p + "dofs")}',
            d.n("exploratory_aggregates", p + "max_residual_N", "s4"),
            d.n("exploratory_aggregates", p + "r_x_N", "f6"),
            d.n("exploratory_aggregates", p + "e_total_J", "f6"),
            d.n("exploratory_aggregates", p + "d_steel_cum_J", "f6"),
            d.n("exploratory_aggregates", p + "eps_p_avg", "f9"),
            d.n("exploratory_aggregates", p + "non_aff", "s4" if index == 0 else "f9"),
        ])

    t3_s225_rows = []
    for index in range(4):
        p = f"t3_nonaff_plast/spatial_225mm/observables/{index}/"
        t3_s225_rows.append([
            f'<code>{d.s("exploratory_aggregates", p + "name")}</code>',
            d.n("exploratory_aggregates", p + "d01", "s4"),
            d.n("exploratory_aggregates", p + "d12", "s4"),
            d.n("exploratory_aggregates", p + "ratio", "f3"),
            d.n("exploratory_aggregates", p + "decay_threshold", "s4"),
            d.n("exploratory_aggregates", p + "decay_margin", "s4"),
            d.n("exploratory_aggregates", p + "abs_margin", "s4"),
            d.n("exploratory_aggregates", p + "p_obs", "f3"),
        ])

    t3_s300_rows = []
    for index in range(3):
        p = f"t3_nonaff_plast/spatial_300mm/observables/{index}/"
        t3_s300_rows.append([
            f'<code>{d.s("exploratory_aggregates", p + "name")}</code>',
            d.n("exploratory_aggregates", p + "d01", "s4"),
            d.n("exploratory_aggregates", p + "d12", "s4"),
            d.n("exploratory_aggregates", p + "ratio", "f3"),
            d.n("exploratory_aggregates", p + "decay_threshold", "s4"),
            d.n("exploratory_aggregates", p + "decay_margin", "s4"),
            d.n("exploratory_aggregates", p + "abs_margin", "s4"),
            d.n("exploratory_aggregates", p + "p_obs", "f3"),
        ])

    t3_step_rows = []
    for index in range(4):
        p = f"t3_nonaff_plast/step_invariance_L1/observables/{index}/"
        t3_step_rows.append([
            f'<code>{d.s("exploratory_aggregates", p + "name")}</code>',
            d.n("exploratory_aggregates", p + "delta_225mm", "s4"),
            d.n("exploratory_aggregates", p + "delta_300mm", "s4"),
        ])

    t3_quad_rows = []
    for index in range(3):
        p = f"t3_nonaff_plast/quadrature/l1_sequence/{index}/"
        t3_quad_rows.append([
            f'<code>{d.s("exploratory_aggregates", p + "grid")}</code>',
            d.n("exploratory_aggregates", p + "w_trap_J", "f9"),
            d.n("exploratory_aggregates", p + "gap_J", "f9"),
            d.n("exploratory_aggregates", p + "w_trap_over_s_e", "f12"),
            d.n("exploratory_aggregates", p + "gap_over_s_e", "s6"),
            d.n("exploratory_aggregates", p + "abs_gap_over_s_e", "s4"),
            d.n("exploratory_aggregates", p + "margin", "s4"),
        ])

    rows = []
    for index in range(3):
        p = f"h8/intervals/{index}/"
        rows.append([
            f'<code>{d.s("exploratory_aggregates", p + "bounds")}</code>',
            d.n("exploratory_aggregates", p + "base", "s9"),
            d.n("exploratory_aggregates", p + "restreint", "s9"),
            d.n("exploratory_aggregates", p + "complet", "s9"),
            d.n("exploratory_aggregates", p + "quadrature", "s9"),
            d.n("exploratory_aggregates", p + "etats", "s9"),
            d.n("exploratory_aggregates", p + "total", "s9"),
        ])
    rows.append([
        "<strong>Total</strong>",
        d.n("exploratory_aggregates", "h8/work_J/bisect1", "s9"),
        d.n("exploratory_aggregates", "h8/work_J/bisect2_restricted", "s9"),
        d.n("exploratory_aggregates", "h8/work_J/bisect2_complete", "s9"),
        d.n("exploratory_aggregates", "h8/work_J/quadrature_difference", "s9"),
        d.n("exploratory_aggregates", "h8/work_J/states_difference", "s9"),
        d.n("exploratory_aggregates", "h8/work_J/total_difference", "s9"),
    ])

    return f"""
<section id="etudes-exploratoires"><h2>Études exploratoires : tirant élastique Wu, bilan énergie-travail à huit millimètres et vérification numérique <code>T3-NONAFF-PLAST</code></h2>
<p>Cette extension sépare une minuscule source publique bibliographique
<code>article/wu_elastic_source.json</code> {d.ref("wu_public_source")} des agrégats dérivés originaux
<code>article/exploratory_aggregates.json</code> {d.ref("exploratory_aggregates")}, avec la notice
<code>article/exploratory_notice.md</code> {d.ref("exploratory_notice")}. Le rapport brut et les
sorties de calcul ne sont pas publiés : {d.lit("exploratory_notice", "aucune reproductibilité publique de données absentes")}
n'est revendiquée et {d.lit("exploratory_notice", "aucune reproduction de tableau ou de données tierces")}
n'est publiée.</p>

<h3>Confrontation élastique exploratoire rétrospective du tirant Wu</h3>
<p>La source primaire est {d.s("wu_public_source", "wu/author")} ({d.s("wu_public_source", "wu/year")}),
« {d.s("wu_public_source", "wu/title")} », {d.s("wu_public_source", "wu/document")},
{d.s("wu_public_source", "wu/institution")}, <span class="ref">DOI {d.s("wu_public_source", "wu/doi")}</span>,
licence {d.s("wu_public_source", "wu/license")} {d.ref("wu_public_source")}. Aucun identifiant individuel
de spécimen ni aucune table tierce ne sont reproduits. La confrontation est
{d.lit("exploratory_notice", "rétrospective, non aveugle et non indépendante")} ; elle ne constitue
{d.lit("exploratory_notice", "aucune validation expérimentale ou structurelle")} et n'établit aucune causalité.</p>
<p>Conventions : <code>R_K = (K_exp − K_ref) / K_ref</code> est positif quand l'essai est plus raide que la
référence, et <code>R_ε = (Δε_exp − Δε_ref) / Δε_ref</code> est positif quand la déformation expérimentale
dépasse la référence, avec <code>Δε_ref = ΔP / K_ref</code>. La référence est la raideur composite vérifiée
sur les {d.n("exploratory_aggregates", "wu/reference_formulations")} formulations de volume net du béton sur le
même maillage, comparées séparément sans moyenne. Sous hypothèse de zéro <code>H1</code> (valeurs tabulées), l'intervalle
<code>0→10 kN</code> donne sur les {d.n("exploratory_aggregates", "wu/conditions")} conditions une plage
signée <code>R_K</code> de +{d.n("exploratory_aggregates", "wu/h1_0_10/r_k_min", "f2", "pct")} % à
+{d.n("exploratory_aggregates", "wu/h1_0_10/r_k_max", "f2", "pct")} % et <code>R_ε</code> de
{d.n("exploratory_aggregates", "wu/h1_0_10/r_eps_min", "f2", "pct")} % à
{d.n("exploratory_aggregates", "wu/h1_0_10/r_eps_max", "f2", "pct")} % {d.ref("exploratory_aggregates")}.
Sous <code>H2</code>, numériquement identique à <code>H1</code>, aucun chiffre distinct n'est produit.
Sous sensibilité d'origine <code>H3</code> (origine <code>Eq A.1</code> non arrondie, matériaux tabulés
seuls), la plage <code>0→10 kN</code> devient <code>R_K</code> de
+{d.n("exploratory_aggregates", "wu/h3_0_10/r_k_min", "f2", "pct")} % à
+{d.n("exploratory_aggregates", "wu/h3_0_10/r_k_max", "f2", "pct")} % et <code>R_ε</code> de
{d.n("exploratory_aggregates", "wu/h3_0_10/r_eps_min", "f2", "pct")} % à
{d.n("exploratory_aggregates", "wu/h3_0_10/r_eps_max", "f2", "pct")} % ; les signes restent inchangés,
la plage est plus resserrée, <code>H3</code> ne porte que sur <code>0→10</code> et <code>0→Pcr</code>,
et <code>10→Pcr</code> est invariant au zéro. Sur <code>10 kN→Pcr</code>, la série à retrait élevé
({d.n("exploratory_aggregates", "wu/h1_10_pcr_high_shrinkage/conditions")} conditions) présente une plage
agrégée <code>R_K</code> entièrement négative, de
{d.n("exploratory_aggregates", "wu/h1_10_pcr_high_shrinkage/r_k_min", "f2", "pct")} % à
{d.n("exploratory_aggregates", "wu/h1_10_pcr_high_shrinkage/r_k_max", "f2", "pct")} %, soit une inversion
du signe observé sur <code>0→10 kN</code>, avec <code>R_ε</code> de
+{d.n("exploratory_aggregates", "wu/h1_10_pcr_high_shrinkage/r_eps_min", "f2", "pct")} % à
+{d.n("exploratory_aggregates", "wu/h1_10_pcr_high_shrinkage/r_eps_max", "f2", "pct")} % ; dans cette
série, <code>10 kN</code> représente environ
{d.n("exploratory_aggregates", "wu/h1_10_pcr_high_shrinkage/load_10kn_fraction_of_pcr_min", "f0", "pct")} %
à {d.n("exploratory_aggregates", "wu/h1_10_pcr_high_shrinkage/load_10kn_fraction_of_pcr_max", "f0", "pct")} %
de <code>Pcr</code>. À titre de contexte, la série à faible retrait reste autour de zéro, avec une plage
agrégée <code>R_K</code> de
{d.n("exploratory_aggregates", "wu/h1_10_pcr_low_shrinkage/r_k_min", "f2", "pct")} % à
+{d.n("exploratory_aggregates", "wu/h1_10_pcr_low_shrinkage/r_k_max", "f2", "pct")} % sur
<code>10 kN→Pcr</code> {d.ref("exploratory_aggregates")}. Aucune combinaison entre blocs, aucun calage,
aucun seuil expérimental et aucune moyenne entre conditions ne sont appliqués.</p>
<p>Limites et incertitudes : un seul spécimen par condition, aucune répétition, incertitudes non
documentées et à ne pas supposer nulles sur charge, jauge, modules, géométrie et lectures ; valeurs
arrondies, zéro et résolution de jauge non documentés ; origine à <code>P = 0</code> tabulée comme calculée
par <code>Eq A.1</code> et non lecture confirmée, avec un écart inexpliqué pour
{d.n("exploratory_aggregates", "wu/limits/origin_tabulated_mismatch_conditions")} conditions ; coefficient
de Poisson non mesuré, fixé à zéro. La jauge de
{d.n("exploratory_aggregates", "wu/limits/gauge_length_m", "f0", "mm")} mm est
{d.lit("exploratory_notice", "supposée centrée par déduction géométrique")} dans un prisme de
{d.n("exploratory_aggregates", "wu/limits/prism_length_m", "f0", "mm")} mm ;
{d.lit("exploratory_notice", "sous cette hypothèse")},
{d.n("exploratory_aggregates", "wu/limits/outside_gauge_each_end_m", "f0", "mm")} mm restent hors jauge à
chaque extrémité. La longueur de transfert de
{d.n("exploratory_aggregates", "wu/limits/transfer_length_min_m", "f0", "mm")} à
{d.n("exploratory_aggregates", "wu/limits/transfer_length_max_m", "f0", "mm")} mm n'est pas entièrement
hors jauge et l'hypothèse de déformation uniforme sur la jauge reste une approximation.</p>
<p>Par ailleurs, la durée de la série à retrait élevé présente un écart non tranché entre
{d.lit("exploratory_notice", "3½ semaines")} et {d.lit("exploratory_notice", "4 semaines")} selon la
lecture.</p>
<p>Le modèle est élastique linéaire sans retrait, fluage, endommagement ni fissuration, avec acier élastique,
adhérence parfaite, barre droite unique et champ uniforme ; il ne vérifie que la raideur composite
unidimensionnelle, sans conclusion causale ni validation {d.ref("exploratory_notice")}.</p>

<h3>Bilan incrémental énergie-travail conditionnel du niveau <code>h = 8 mm</code></h3>
<p>Les repères historiques restent conservés : la chute principale de <code>bisect-1</code> se situe
entre les fractions {d.n("h8_bisect1", "energy_and_drop_checks/bisect_dominant_drop/before_fraction", "f2")}
et {d.n("h8_bisect1", "energy_and_drop_checks/bisect_dominant_drop/after_fraction", "f3")}, celle de
<code>bisect-2</code> entre
{d.n("h8_bisect2", "localization_only/dominant_drop/before_fraction", "g")} et
{d.n("h8_bisect2", "localization_only/dominant_drop/after_fraction", "g")}, avec une résolution de
{d.n("h8_bisect2", "localization_only/dominant_drop/grid_resolution", "g")} toujours supérieure à la cible
{d.n("h8_bisect2", "localization_only/target_grid_resolution", "g")} non atteinte {d.ref("h8_bisect1")}
{d.ref("h8_bisect2")}. La première paire échoue définitivement les critères globaux : écart de travail
{d.n("h8_bisect1", "successive_pair_reference_to_bisect1/stability_failing_fields/work_gap_J/max_relative_difference", "f2", "pct")} %
au-dessus du seuil de stabilité de
{d.n("h8_bisect1", "frozen_protocol_unchanged/stability_relative_tolerance", "f0", "pct")} %, amplitude de
{d.n("h8_bisect1", "successive_pair_reference_to_bisect1/amplitude/relative_difference", "f2", "pct")} %
au-dessus du seuil de convergence de
{d.n("h8_bisect1", "frozen_protocol_unchanged/convergence_relative_tolerance", "f0", "pct")} % et travail
trapézoïdal à
{d.n("h8_bisect1", "successive_pair_reference_to_bisect1/convergence_failing_fields/work_trapezoid_J/max_relative_difference", "f2", "pct")} % ;
la paire <code>bisect-1</code> → <code>bisect-2</code> échoue encore sur l'écart de travail à
{d.n("h8_bisect2", "pair_bisect1_to_bisect2/work_gap_J_max_relative_difference", "f2", "pct")} %.
L'unique tentative <code>bisect-3</code> est refusée par le solveur avec le code
{d.n("h8_bisect3", "run_refusal/solver_returncode")}, sortie standard vide
({d.n("h8_bisect3", "run_refusal/stdout_size_bytes")} octet), aucun pas accepté et aucune relance
{d.ref("h8_bisect3")} ; le dernier intervalle accepté reste celui de <code>bisect-2</code>.</p>
<p>Dans la fenêtre acceptée <code>{d.n("exploratory_aggregates", "h8/window_min", "f2")}</code> à
<code>{d.n("exploratory_aggregates", "h8/window_max", "f2")}</code>, les
{d.n("exploratory_aggregates", "h8/substeps_total")} sous-pas vrais
({d.n("exploratory_aggregates", "h8/substeps_bisect1")} pour <code>bisect-1</code> et
{d.n("exploratory_aggregates", "h8/substeps_bisect2")} pour <code>bisect-2</code>) reçoivent tous le statut
<code>cohérent</code> sous les seules hypothèses <code>H_R</code> (résultante entre les bornes imprimées
sur le sous-pas non imprimé), <code>H_D</code> (dissipation supplémentaire hors fissuration positive ou nulle) et d'équilibre supposé. Indépendamment de <code>H_R</code> et <code>H_D</code>, les
{d.n("exploratory_aggregates", "h8/energy_recomposition_states")} états de recomposition d'énergie et
les {d.n("exploratory_aggregates", "h8/reaction_controls")} contrôles de réaction réussissent tous, avec
{d.n("exploratory_aggregates", "h8/closed_platens")} plateaux fermés et
{d.n("exploratory_aggregates", "h8/open_platens")} ouvert {d.ref("exploratory_aggregates")}. Ni
<code>H_R</code> ni <code>H_D</code> ne sont observables depuis la sortie standard. La marge minimale
<code>M − B</code> vaut {d.n("exploratory_aggregates", "h8/min_margin_M_minus_B_J", "s9")} J, avec
<code>M</code> minimal {d.n("exploratory_aggregates", "h8/min_M_J", "s9")} J et <code>B</code> minimal
{d.n("exploratory_aggregates", "h8/min_B_J", "s9")} J. Un sous-pas présente <code>ΔE &lt; 0</code> et
{d.n("exploratory_aggregates", "h8/negative_gap_trap_steps")} sous-pas un diagnostic de quadrature
<code>Δgap</code> négatif, sans effet sur le statut ; la sensibilité <code>δ</code> est conventionnelle et
n'est pas une borne d'erreur.</p>
<p>La décomposition descriptive du travail trapézoïdal entre <code>bisect-2</code> complet, <code>bisect-2</code>
restreint aux bornes communes et <code>bisect-1</code> est une identité arithmétique sur les états
imprimés ; elle ne déduit aucun statut ni refus. La cohérence conditionnelle sous <code>H_R</code>,
<code>H_D</code> et l'équilibre supposé porte sur les sous-pas vrais et leur statut <code>cohérent</code>,
pas sur cette identité arithmétique {d.ref("exploratory_aggregates")}. L'écart total de
{d.n("exploratory_aggregates", "h8/work_J/total_difference", "s9")} J se décompose en
{d.n("exploratory_aggregates", "h8/work_J/quadrature_difference", "s9")} J de quadrature et
{d.n("exploratory_aggregates", "h8/work_J/states_difference", "s9")} J d'états. L'écart de quadrature
domine sur l'intervalle <code>{d.s("exploratory_aggregates", "h8/intervals/0/bounds")}</code>, qui contient
la baisse de force <code>{d.n("h8_bisect2", "localization_only/dominant_drop/before_fraction", "g")}→{d.n("h8_bisect2", "localization_only/dominant_drop/after_fraction", "g")}</code> ; il devient négatif sur l'intervalle
<code>{d.s("exploratory_aggregates", "h8/intervals/1/bounds")}</code> et s'annule sur
<code>{d.s("exploratory_aggregates", "h8/intervals/2/bounds")}</code>, où aucun point intermédiaire n'est
ajouté. Les deux points intermédiaires propres à <code>bisect-2</code> restent dans les extrêmes grossiers,
sans dépassement, mais ne prouvent pas <code>H_R</code>.</p>
{table("Décomposition descriptive du travail trapézoïdal (J)",
       ["intervalle", "base", "fin restreint", "fin complet", "Δ quadrature", "Δ états", "Δ total"],
       rows, d.ref("exploratory_aggregates"))}
<p>Limites : seuls les états finaux acceptés sont disponibles, sans chemin de force, itérés Newton ni
historique de résidus ; seule la résultante verticale des plateaux fermés travaille ; aucun contrôle de
<code>gap</code> n'est appliqué et la décomposition ne sépare pas les erreurs internes non imprimées. Ce
bilan énergie-travail ne mesure aucune dissipation physique et ne prouve ni stabilité, ni convergence
spatiale ou temporelle, ni snap-back, ni validation expérimentale, ni causalité
{d.ref("exploratory_notice")}.</p>

<h3>Vérification numérique exploratoire <code>{d.s("exploratory_aggregates", "t3_nonaff_plast/campaign")}</code></h3>
<p>Cette sous-section intègre les agrégats dérivés hors ligne de la campagne
<code>{d.s("exploratory_aggregates", "t3_nonaff_plast/campaign")}</code>
({d.n("exploratory_aggregates", "t3_nonaff_plast/cases_completed")}/{d.n("exploratory_aggregates", "t3_nonaff_plast/cases_total")}
cas complets, {d.n("exploratory_aggregates", "t3_nonaff_plast/cumulative_steps")} pas cumulés,
{d.n("exploratory_aggregates", "t3_nonaff_plast/refusals")} refus,
{d.n("exploratory_aggregates", "t3_nonaff_plast/inconclusive")} cas non conclus, durée murale cumulée
{d.n("exploratory_aggregates", "t3_nonaff_plast/wall_time_s", "f3")} s) au verdict agrégé
<code>{d.s("exploratory_aggregates", "t3_nonaff_plast/verdict")}</code> {d.ref("exploratory_aggregates")}.
Il s'agit d'une {d.lit("exploratory_notice", "vérification numérique uniquement dans les tolérances préenregistrées")} :
{d.lit("exploratory_notice", "aucun essai expérimental n'est comparé")} et ce statut
{d.lit("exploratory_notice", "ne démontre aucun ordre de convergence")}. Tous les cas vérifient une dissipation
béton nulle ({d.n("exploratory_aggregates", "t3_nonaff_plast/concrete_dissipation_max_J", "f0")} J ≤
{d.n("exploratory_aggregates", "t3_nonaff_plast/concrete_dissipation_tol_J", "s1")} J) et un résidu maximal
de {d.n("exploratory_aggregates", "t3_nonaff_plast/max_residual_N", "s4")} N sous le plancher de tolérance
{d.n("exploratory_aggregates", "t3_nonaff_plast/residual_tol_N", "s1")} N.</p>
{table("Six cas T3-NONAFF-PLAST et états finaux à déplacement final imposé",
       ["cas", "domaine / niveau / grille", "pas", "nœuds / T3 / segments / DDL", "résidu max (N)",
        "<code>R_x</code> (N)", "<code>E_total</code> (J)", "<code>D_steel_cum</code> (J)",
        "<code>eps_p_avg</code>", "<code>non_aff</code>"],
       t3_case_rows, d.ref("exploratory_aggregates"))}
<p>Contrôle analytique rectangle (<code>{d.s("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/case_id")}</code>) :
<code>W_exact</code> = {d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/w_exact_J", "f9")} J et
<code>E_total + D_steel_cum</code> =
{d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/e_plus_d_J", "f9")} J, soit un écart de
{d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/energy_diff_J", "f0")} J
(≤ {d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/energy_tol_J", "s7")} J) ; réaction
analytique et pilotée {d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/r_x_exact_N", "f6")} N
(écart {d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/r_x_diff_N", "f0")} N ≤
{d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/r_x_tol_N", "f6")} N) ; erreurs maximales de
déplacement <code>|Δu_x|</code> =
{d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/max_abs_du_x_m", "s4")} m et
<code>|Δu_y|</code> =
{d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/max_abs_du_y_m", "s4")} m ;
<code>non_aff</code> = {d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/non_aff", "s4")}
(≤ {d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/non_aff_tol", "s1")}). Sur les trapèzes,
<code>non_aff</code> reste au moins égal à
{d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/trapezoid_non_aff_min", "f5")}
(≥ {d.n("exploratory_aggregates", "t3_nonaff_plast/rectangle_analytic/trapezoid_non_aff_floor", "s1")})
{d.ref("exploratory_aggregates")}.</p>
<p>Évaluation spatiale décisive à
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/displacement_mm", "f2")} mm : la plastification
partielle est vérifiée sur les trois maillages
({d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/plastic_segments/L0")}/{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/total_segments/L0")}
segments en <code>L0</code>,
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/plastic_segments/L1")}/{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/total_segments/L1")}
en <code>L1</code> et
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/plastic_segments/L2")}/{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/total_segments/L2")}
en <code>L2</code>). Les critères préenregistrés d'accord absolu
(<code>d12</code> ≤ {d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/abs_tol", "s1")}) et de
décroissance (<code>d12</code> ≤
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/decay_factor", "f2")} <code>d01</code>) sont
satisfaits directement sans exception, donnant le statut
<code>{d.s("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/status")}</code> ;
<code>p_obs</code> reste purement descriptif {d.ref("exploratory_aggregates")}.</p>
{table(f'Évaluation spatiale décisive à {d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/displacement_mm", "f2")} mm (statut <code>{d.s("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/status")}</code>)',
       ["observable", "<code>d01</code>", "<code>d12</code>", "ratio <code>d12/d01</code>",
        f'seuil {d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/decay_factor", "f2")} <code>d01</code>',
        "marge décroissance", "marge absolue",
        "<code>p_obs</code> descriptif"],
       t3_s225_rows, d.ref("exploratory_aggregates"))}
<p>Évaluation spatiale complémentaire à
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/displacement_mm", "f1")} mm : sous
plastification totale monotone, l'identité plastique est exacte à
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/plastic_identity_diff_J", "s4")} J
(≤ {d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/plastic_identity_tol_J", "s4")} J) ; la
famille plastique est donc un {d.lit("exploratory_notice", "invariant exact exclu de la preuve spatiale")}.
De plus, <code>E_total</code> et <code>R_x</code> vérifient la dépendance
<code>{d.lit("exploratory_notice", "ΔE_total = ½ U ΔR_x")}</code> avec <code>½ U</code> =
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/half_u_m", "f4")} m :
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/delta_e_total_L1_L0_J", "f6")} J pour
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/delta_r_x_L1_L0_N", "f6")} N entre
<code>L1</code> et <code>L0</code>, et
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/delta_e_total_L2_L0_J", "f6")} J pour
{d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/delta_r_x_L2_L0_N", "f6")} N entre
<code>L2</code> et <code>L0</code>. Elles sont donc rapportées comme une famille liée, en complément du niveau
décisif, au statut <code>{d.s("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/status")}</code>
{d.ref("exploratory_aggregates")}.</p>
{table(f'Évaluation spatiale complémentaire à {d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/displacement_mm", "f1")} mm (famille plastique exclue, statut <code>{d.s("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/status")}</code>)',
       ["observable", "<code>d01</code>", "<code>d12</code>", "ratio <code>d12/d01</code>",
        f'seuil {d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/decay_factor", "f2")} <code>d01</code>',
        "marge décroissance", "marge absolue",
        "<code>p_obs</code> descriptif"],
       t3_s300_rows, d.ref("exploratory_aggregates"))}
<p>Invariance au pas de chargement en <code>L1</code> (grilles <code>G1</code>, <code>G2</code>,
<code>G4</code>) : sous charge monotone sans décharge, l'écart normalisé maximal <code>Δ_inv</code> atteint
{d.n("exploratory_aggregates", "t3_nonaff_plast/step_invariance_L1/max_delta_inv", "s4")} sous le seuil
{d.n("exploratory_aggregates", "t3_nonaff_plast/step_invariance_L1/tol", "s1")}, au statut
<code>{d.s("exploratory_aggregates", "t3_nonaff_plast/step_invariance_L1/status")}</code> ; cette
{d.lit("exploratory_notice", "invariance au pas sous charge monotone sans décharge")} ne démontre jamais une
convergence temporelle {d.ref("exploratory_aggregates")}.</p>
{table('Invariance au pas en <code>L1</code> sur les grilles <code>G1</code>, <code>G2</code> et <code>G4</code>',
       ["observable",
        f'<code>Δ_inv</code> à {d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_225mm/displacement_mm", "f2")} mm',
        f'<code>Δ_inv</code> à {d.n("exploratory_aggregates", "t3_nonaff_plast/spatial_300mm/displacement_mm", "f1")} mm'],
       t3_step_rows, d.ref("exploratory_aggregates"))}
<p>Diagnostic de quadrature et bilan de travail : chacun des
{d.n("exploratory_aggregates", "t3_nonaff_plast/cases_total")} cas vérifie la borne individuelle
<code>|gap_J|/S_E,case</code> ≤
{d.n("exploratory_aggregates", "t3_nonaff_plast/quadrature/bound", "s1")}, donnant le statut
<code>{d.s("exploratory_aggregates", "t3_nonaff_plast/quadrature/status")}</code>. Sur l'échelle commune
<code>L1</code> <code>S_E</code> =
{d.n("exploratory_aggregates", "t3_nonaff_plast/quadrature/common_scale_L1_J", "f9")} J, le rapport
<code>gap_J/S_E</code> passe de
{d.n("exploratory_aggregates", "t3_nonaff_plast/quadrature/l1_sequence/0/gap_over_s_e", "s4")}
(<code>G1</code>) à
{d.n("exploratory_aggregates", "t3_nonaff_plast/quadrature/l1_sequence/1/gap_over_s_e", "s4")}
(<code>G2</code>) puis
{d.n("exploratory_aggregates", "t3_nonaff_plast/quadrature/l1_sequence/2/gap_over_s_e", "s4")}
(<code>G4</code>) ; à titre purement descriptif, l'écart maximal entre grilles <code>L1</code> (paire
<code>G1</code>–<code>G4</code>) vaut
{d.n("exploratory_aggregates", "t3_nonaff_plast/quadrature/max_grid_diff_L1", "s6")}, et <code>gap_J</code>
n'est pas une dissipation physique {d.ref("exploratory_aggregates")}.</p>
{table(f'Séquence de quadrature en <code>L1</code> (statut <code>{d.s("exploratory_aggregates", "t3_nonaff_plast/quadrature/status")}</code>)',
       ["grille", "<code>W_trap</code> (J)", "<code>gap_J</code> (J)", "<code>W_trap/S_E</code>",
        "<code>gap_J/S_E</code>", "<code>|gap_J|/S_E</code>", "marge"],
       t3_quad_rows, d.ref("exploratory_aggregates"))}
<p>Limites de <code>{d.s("exploratory_aggregates", "t3_nonaff_plast/campaign")}</code> :
{d.lit("exploratory_notice", "Béton élastique sans fissuration et acier élastoplastique en adhérence parfaite")}
sur une seule barre droite, sans endommagement ni contrôle des contraintes béton ; trois maillages emboîtés
seulement, {d.lit("exploratory_notice", "p_obs restant purement descriptif")}, avec
{d.lit("exploratory_notice", "maillage non tensoriel, concentrations aux extrémités de barre et bords inclinés non résolues")} ;
trois grilles de pas seulement sans convergence de pas démontrée, et
{d.lit("exploratory_notice", "un seuil plastique dans un pas ou un échec Newton pourrait produire FAIL ou NON_CONCLUANT sans prouver l'absence d'équilibre")} ;
agrégats dérivés hors ligne sans publication du rapport brut ;
{d.lit("exploratory_notice", "Plafond du solveur à 256 nœuds")} en dense direct sans raffinement au-delà de
<code>L2</code> ; enfin, cette vérification
{d.lit("exploratory_notice", "ne résout ni les refus et chutes Ep121/h8/first2, ni les refus Mazars gxy")}
{d.ref("exploratory_notice")}.</p>
</section>"""


def outlook(d):
    check_notched_beam(d)
    last = len(d.get("s3d", "stages")) - 1
    r = f"stages/{last}/runs/0/"
    out = [f"""
<section id="plateformes"><h2>Linux mesuré, Mac non mesuré</h2>
<p>Toutes les mesures de temps et de mémoire viennent de Linux x86-64. Le banc de portabilité contient
des chemins macOS testés avec des réponses simulées, jamais sur un Mac. La portabilité sur Apple
Silicon est une cible, pas un résultat.</p>
</section>

<section id="gpu"><h2>GPU et non-linéaire</h2>
<p>Sur une carte Radeon, la flexion plane a servi à mesurer le produit matrice-vecteur
en double précision sous Vulkan. Deux essais hybrides, un par maillage, confient
le produit projeté au GPU. Le guide de l’article indique les fichiers de mesures.
Le processeur conserve le pilotage du gradient conjugué et le préconditionnement de Jacobi.
Ces essais isolés ne démontrent aucune accélération du solveur.</p>
<p>Dans l'étude 3D sur processeur, pour le plus grand cube, la résolution prend {d.n("s3d", r + "solve_s", "f0")}&nbsp;s sur
{d.n("s3d", r + "total_s", "f0")}&nbsp;s, contre {d.n("s3d", r + "assembly_s", "f0")}&nbsp;s d'assemblage.
Ces temps ne permettent pas de prévoir le gain d'un portage 3D sur GPU, transferts compris. Les mesures de performance en élasticité linéaire ne permettent
pas de prévoir le coût des itérations de Newton en plasticité ou en grandes déformations.</p>
</section>

<section id="cas-publics"><h2>Cas publics de référence</h2>"""]
    out += public_cases(d)
    out.append(f"""
<section id="frottement-plan"><h2>Contact frottant sur triangles</h2>
<p>Dans <code>python/examples/friction_cycle.py</code>, le bord supérieur d’un triangle
élastique est bloqué. Le sommet inférieur peut toucher un plan horizontal rigide.
À chaque pas, le solveur détermine la réaction normale et l’effort tangent à partir
de la souplesse de la structure. En adhérence, la position tangentielle reste fixe.
En glissement, le frottement s’oppose au déplacement relatif et son intensité atteint
le produit du coefficient de Coulomb par la réaction normale.</p>
<p>À mi-charge, la réaction normale est identique à l’aller et au retour.
À l’aller, le sommet glisse vers la droite. Au retour, il adhère encore,
mais l’effort tangent a changé de signe et atteint la limite de frottement.
Le glissement inverse commence au pas suivant. La dissipation cumulée reste
constante pendant l’adhérence et augmente à nouveau pendant ce glissement.</p>
<p>Le test <code>python/tests/test_friction_plane.py</code> compare les
efforts et la dissipation à une solution indépendante qui projette l’effort
d’adhérence sur l’intervalle de Coulomb. Le fichier JSON conserve le trajet
complet. Le fichier VTU décrit le dernier état, après décharge. Ce cas vérifie
la loi discrète avec des déplacements volontairement amplifiés. La dissipation
dépend des incréments choisis et ne constitue pas une mesure expérimentale.</p></section>

<section id="frottement-spatial"><h2>Changement de direction du glissement sur un tétraèdre</h2>
<p>Dans <code>solid/examples/friction_oblique.txt</code>, la face bloquée est
inclinée et le sommet libre vient buter sur un plan horizontal. La force
appliquée garde la même orientation. Pourtant, la direction du glissement
tourne pendant la charge. La raideur varie avec la direction et le déplacement
horizontal influe sur la réaction normale.</p>
<p>Le frottement borne la norme de la force tangentielle. Ses composantes
doivent ensemble rester dans le disque de Coulomb. Pendant le glissement,
la force est opposée au déplacement tangent du pas. Le solveur ajuste son angle
en tenant compte de la variation de la réaction normale.</p>
<p>Pour vérifier ce calcul, <code>solid/tests/test_solid.py</code> cherche
par dichotomie le coefficient qui relie la force de frottement au glissement
et place cette force sur le bord du disque. Le test compare les déplacements,
les réactions et la dissipation à chaque pas. Les mouvements sont amplifiés
pour vérifier les équations en petites déformations. Ce cas ne démontre
pas la convergence pour un ensemble quelconque de contacts.</p></section>

<section id="mazars"><h2>Pourquoi la compression peut endommager le béton</h2>
<p>Quand on comprime une plaque dans son plan, elle peut épaissir.
En contraintes planes, la contrainte normale aux faces est nulle mais la
déformation suivant l’épaisseur peut être positive. Le modèle local de Mazars
tient compte de cet allongement. Il mesure la norme des déformations principales
positives et conserve dans chaque triangle le maximum atteint à l’équilibre.</p>
<p>La traction et la compression ont chacune leur loi d’endommagement.
Les contraintes élastiques principales déterminent leur poids dans la rigidité
restante. Au retour à déformation nulle, la convention de calcul donne un
endommagement instantané nul. Le maximum mémorisé subsiste et détermine
la pente de recharge à direction constante. Pour suivre l’histoire du matériau,
il faut donc lire aussi <code>kappa</code>.</p>
<p>Le fichier <code>plane/examples/mazars_strip.txt</code> impose un cycle de
traction. Le script <code>python/examples/mazars_strip.py</code> enregistre
les états successifs par triangle en JSON et les champs finaux en VTU.
Quand un triangle perd toute rigidité, le solveur vérifie que les appuis
du maillage restant suffisent encore à déterminer les déplacements libres.
Dans <code>plane/tests/test_plane.py</code>, un essai complémentaire
fait tourner les directions principales autour du centre libre d’une plaque.
La comparaison aux contraintes analytiques vérifie en particulier le cisaillement
et la compression biaxiale. La résolution par itérations sécantes peut échouer
au-delà du pic de charge. La localisation dépend du maillage car cette loi
ne fixe aucune longueur de régularisation. Ces essais ne valident pas encore
la rupture d’une poutre entaillée.</p></section>

<section id="at2"><h2>Quelle énergie faut-il pour étendre une fissure ?</h2>
<p>Dans le modèle de champ de phase <code>AT2</code>, la fissure est représentée par
une bande où le matériau perd sa rigidité. Le champ de dommage est continu
entre triangles. Une longueur interne fixe l’échelle de variation de ce
champ. Une bande très étroite coûte de l’énergie parce que le dommage
varie vite dans l’espace. Une bande très large en coûte aussi parce qu’un
plus grand volume de matériau est endommagé.</p>
<p>À chaque étape du chargement, le solveur alterne deux calculs. Il
équilibre les déplacements à dommage fixé, puis minimise l’énergie par
rapport au dommage à déplacements fixés. À chaque nœud, la borne inférieure
reste le dommage atteint au dernier pas accepté. On peut ainsi décharger la
bande sans effacer la fissure. Le contrôle final porte sur l’équilibre et
sur les variations admissibles du dommage au même état. Il ne garantit
pas que cet état soit le minimum global.</p>
<p>Sur la bande de <code>plane/examples/at2_strip.txt</code>, la traction
homogène donne une solution analytique. En imposant une amorce sur le bord
inférieur, on peut aussi vérifier l’énergie de fissuration par une intégration
indépendante sur les triangles. Le guide <code>plane/AT2.md</code> décrit
ces contrôles et celui du profil d’une fissure droite. La loi isotrope
dégrade aussi les zones comprimées et conserve une rigidité résiduelle
dans la fissure. Ces limites comptent en flexion, notamment sous les appuis.
La variante spectrale ne dégrade que la part positive de l’énergie
de déformation en contraintes planes.</p>
<h3>Que se passe-t-il sous le plateau de chargement ?</h3>
<p>Dans l’étude de flexion trois points de la poutre entaillée <code>Ep134</code>,
imposer le même déplacement à tous les nœuds du plateau finit par tirer
sur le béton au centre. Un plateau rigide sans frottement peut seulement
pousser. Le calcul unilatéral laisse donc les nœuds centraux se décoller
pendant la chute de charge. Seuls les bords transmettent alors l’effort.</p>
<p>Le décollement se produit après le maximum de force. Il ne corrige
donc pas la surestimation du pic observée par comparaison avec les
mesures de Grégoire, Rojas-Solano et Pijaudier-Cabot
(<span class="ref">DOI 10.1002/nag.2180, données 10.5281/zenodo.24785838</span>).
La comparaison porte sur la force et l’ouverture de l’entaille.
La course du plateau est une autre grandeur.</p>
<p>Le guide <code>python/studies/notched_beam/README.md</code> décrit
la reproduction de la courbe et de l’animation. Réduire le pas près
de la chute modifie l’écart entre le travail des réactions et la somme
des énergies élastique et de fissuration. Les paramètres restent
illustratifs. Cette éprouvette est réservée au calage et ne fournit
aucune validation indépendante.</p>
<h3>Que prédit le modèle après calage du pic ?</h3>
<p>Dans un calcul distinct, le maillage suit les bords du plateau.
On ajuste le coefficient d’énergie de fissuration sur la seule force
maximale de <code>Ep134</code>. La force au pic coïncide alors par
construction, mais l’ouverture calculée à ce pic reste inférieure à la
moitié de l’ouverture mesurée. Le pic expérimental se situe même au-delà
de la plage commune des ouvertures utilisée pour comparer les courbes.
Le calage porte sur <code>Ep134</code> seul ; <code>Ep235</code> et
<code>Ep121</code> reçoivent les paramètres figés et n’entrent pas dans
l’ajustement. Les pics mesurés avaient déjà été inspectés avant
l’attribution des rôles : ces essais exploratoires ne constituent pas
une validation aveugle.</p>
<p>À paramètres inchangés, sur <code>Ep235</code> de même géométrie
plane, le modèle surestime le maximum de force de
{d.lit("study", "8.35%")} et sous-estime l’ouverture correspondante.
Après récupération d’états spectraux admissibles au plafond d’itérations
ou après échec de la recherche linéaire, les deux solveurs terminent
désormais le contrôle complet <code>Ep121</code> en
{d.n("refine", "cases/baseline/n_steps")} pas, avec les mêmes paramètres,
la même grille et les mêmes tolérances, sans relâchement de seuil.
L’échec historique du contrôle complet, à la
{d.lit("study", "fraction 0.95")} (limite de
Newton), reste conservé comme cas distinct dans les historiques et les
tests du kit ; le calcul partiel plus court ne le remplace pas.</p>
<p>Le contrôle complet atteint sa plus grande force échantillonnée,
{d.n("refine", "cases/baseline/peak/force_N", "f2")} N, à la fraction
{d.n("refine", "cases/baseline/peak/fraction", "f2")} et pour une
ouverture de {d.n("refine", "cases/baseline/peak/cmod_m", "f2", "micro")} µm,
puis chute à {d.n("refine", "cases/baseline/checkpoints/0.95/force_N", "f2")} N
avant de finir à {d.n("refine", "cases/baseline/final/force_N", "f2")} N.
Le pic simulé reste {d.lit("study", "13.77%")} sous le maximum mesuré.
Ce dernier se trouve au-delà de la plage commune des ouvertures, qui s’arrête à
{d.n("refine", "cases/baseline/final/cmod_m", "f2", "micro")} µm.
L’écart RMS de force de {d.lit("study", "537 N")}, le biais
{d.lit("study", "+40 N")} et l’écart absolu maximal
{d.lit("study", "1,411 N", "1 411 N")} ne portent que sur cette plage commune et ne
couvrent pas le maximum mesuré. Le modèle homogène sous-estime donc le
pic de transfert en taille et le décalage d’ouverture : c’est un
résultat de transfert non prédictif, pas une validation.</p>
<p>La chute entre les fractions
{d.n("refine", "cases/baseline/jump/before_fraction", "f2")} et
{d.n("refine", "cases/baseline/jump/after_fraction", "f2")} n’est pas
résolue par cette grille de {d.n("refine", "cases/baseline/n_steps")} pas.
Le plateau unilatéral ne se décolle jamais sur <code>Ep121</code> : aucune
traction de plateau n’est comptée jusqu’au dernier pas. Direct et PCG
concordent sur la force globale, l’ouverture et les énergies, mais leurs
champs nodaux de dommage bruts divergent après le saut, d’environ
{d.lit("study", "0.196")} et {d.lit("study", "0.200")} aux deux derniers
pas. Comparer le champ direct au champ PCG réfléchi par rapport au plan
de symétrie ramène cet écart aux arrondis, montrant que les deux solveurs
choisissent des branches locales d’endommagement symétriques par miroir
autour du couronnement de l’entaille après la chute. Le côté localisé
n’est ni sélectionné de façon unique ni prédit.</p>
<h3>Quel bilan énergétique et quelle sensibilité au pas ?</h3>
<p>L’écart signé entre le travail trapézoïdal et la somme des énergies
élastique et de fissuration est rapporté à deux dénominateurs explicites :
la somme stockée (énergie élastique plus énergie de fissuration) ou le
travail trapézoïdal. Pour le contrôle complet à
{d.n("refine", "cases/baseline/n_steps")} pas, l’écart final vaut
{d.n("refine", "cases/baseline/final/gap_rel_stored", "f3", "pct")} % de
l’énergie stockée et {d.n("refine", "cases/baseline/final/gap_rel_work", "f3", "pct")} %
du travail trapézoïdal. Sur tout le trajet, le maximum relatif coïncide
avec ce point final : {d.n("refine", "cases/baseline/energy/max_gap_rel_stored", "f6", "pct")} %
et {d.n("refine", "cases/baseline/energy/max_gap_rel_work", "f6", "pct")} %
respectivement, à la fraction
{d.n("refine", "cases/baseline/energy/max_gap_rel_stored_fraction", "f2")}.
Le critère global de {d.lit("external", "5")} % reste donc respecté de
justesse, sans bilan énergétique fermé ni convergence revendiquée.</p>
<p>Une seconde grille insère des fractions dans la zone de chute, pour
{d.n("refine", "cases/refined-0.01/n_steps")} pas au total sur le même
maillage et les mêmes paramètres. Son pic échantillonné vaut
{d.n("refine", "cases/refined-0.01/peak/force_N", "f2")} N à la fraction
{d.n("refine", "cases/refined-0.01/peak/fraction", "f2")}, soit
+{d.n("refine", "comparisons_vs_baseline/refined-0.01/peak/force_difference_N", "f3")} N
(+{d.n("refine", "comparisons_vs_baseline/refined-0.01/peak/force_relative", "f3", "pct")} %).
La chute principale se resserre entre les fractions
{d.n("refine", "cases/refined-0.01/jump/before_fraction", "f2")} et
{d.n("refine", "cases/refined-0.01/jump/after_fraction", "f2")}, avec
{d.n("refine", "cases/refined-0.01/jump/drop_N", "f3")} N
({d.n("refine", "cases/refined-0.01/jump/relative_drop", "f2", "pct")} %),
et la grille révèle une seconde chute de
{d.n("refine", "cases/refined-0.01/force_drops/1/drop_N", "f3")} N
({d.n("refine", "cases/refined-0.01/force_drops/1/relative_drop", "f2", "pct")} %)
entre {d.n("refine", "cases/refined-0.01/force_drops/1/before_fraction", "f2")} et
{d.n("refine", "cases/refined-0.01/force_drops/1/after_fraction", "f2")}.</p>
<p>Pour la grille raffinée, l’écart final tombe à
{d.n("refine", "cases/refined-0.01/final/gap_rel_stored", "f3", "pct")} %
de l’énergie stockée et
{d.n("refine", "cases/refined-0.01/final/gap_rel_work", "f3", "pct")} %
du travail trapézoïdal. Le maximum relatif n’est plus au point final mais
juste après la chute principale, à la fraction
{d.n("refine", "cases/refined-0.01/energy/max_gap_rel_stored_fraction", "f2")} :
{d.n("refine", "cases/refined-0.01/energy/max_gap_rel_stored", "f6", "pct")} %
de l’énergie stockée et
{d.n("refine", "cases/refined-0.01/energy/max_gap_rel_work", "f6", "pct")} %
du travail trapézoïdal, légèrement au-dessus des maxima du pas à pas. Sur
le dernier intervalle commun entre les fractions
{d.n("refine", "cases/baseline/checkpoints/0.95/fraction", "f2")}
et {d.n("refine", "cases/baseline/final/fraction", "f2")}, la différence
entre l’accroissement du gap raffiné et celui du pas à pas représente
{d.n("refine", "comparisons_vs_baseline/refined-0.01/common_intervals/interval_0_95_to_1_00/share_of_final_gap_difference", "f2", "pct")} %
de la différence de gap final. Ces deux grilles partagent un seul maillage
et un seul spécimen : elles ne démontrent ni convergence en pas, ni
convergence en maillage, ni bilan énergétique fermé, et n’attribuent pas
causalement cet écart.</p>
<p>Un kit d’audit externe hors ligne,
<code>python/studies/notched_beam/external/README.md</code>, vérifie les
enregistrements extraits, recalcule le calage sur <code>Ep134</code> et
contrôle les historiques sans solveur ni réseau. Ses seuils d’écart
énergétique sont empiriques et propres à ces historiques :
{d.lit("external", "0.1")} % avant le premier pic de force et
{d.lit("external", "5")} % globalement. Une charge augmentée de
{d.lit("external", "2 %")} peut passer et biaiser <code>Gc</code> d’environ
−{d.lit("external", "3.88 %")}. Les résidus déclarés restent bornés
séparément à {d.lit("external", "1e-10")} en mécanique et
{d.lit("external", "1e-9")} en dommage, sans preuve que le solveur ait
tourné. Le contrôle complet enregistré d’<code>Ep121</code> est résolu et
audité ; c’est une mesure historique pré-J2, non rejouée après le correctif de
plasticité. L’échec historique et le calcul partiel plus court restent des
enregistrements distincts. Aucune validation expérimentale ni externe
n’est acquise : le kit n’a pas été envoyé et ses tests synthétiques ne
valident que le kit.</p>
{spatial_study(d)}
{h8_refinement(d)}</section>
{uncertainty_study(d)}
<section id="tetra-hyperelastique"><h2>Grande déformation sur tétraèdres</h2>
<p>Un tétraèdre soumis à des étirements suivant ses arêtes peut ensuite tourner
sans emmagasiner davantage d’énergie. Les contraintes et les forces tournent avec
lui. Pour calculer les réactions sur les faces initiales, le solveur utilise les
contraintes nominales. Pour décrire les efforts par unité de surface déformée,
il fournit les contraintes de Cauchy.</p>
<p>Dans <code>solid/tests/test_solid.py</code>, les étirements principaux donnent
directement les forces à appliquer et l’énergie attendue. Le test impose d’abord
les déplacements, puis remplace un déplacement par la force correspondante.
Il vérifie que le solveur retrouve la même déformation après rotation. Un autre
essai contrôle qu’un demi-tour rigide laisse l’énergie et les contraintes nulles.</p>
<p>Lorsque le coefficient de Poisson est négatif, le terme quadratique
en logarithme du volume relatif a un coefficient négatif. En compression
homogène extrême, l’énergie de cette loi décroît alors sans borne inférieure.
Le solveur et Python conservent sa valeur signée. La convergence numérique
ne garantit donc pas la stabilité du matériau dans ce régime.</p>
<p>Le solveur compare deux calculs du déterminant du gradient de déformation.
Il refuse une orientation inversée et peut aussi refuser une compression extrême
si les calculs divergent. Ces essais analytiques ne mesurent pas la précision
en flexion ou sur un maillage très distordu.</p></section>

<section id="bande-hyperelastique"><h2>Grande déformation en contraintes planes</h2>
<p>Dans chaque triangle, le solveur détermine l’étirement positif de l’épaisseur qui annule
la contrainte normale hors du plan. Il tient compte de la variation de cet étirement dans
la tangente de Newton. Les réactions proviennent du premier tenseur de Piola-Kirchhoff
sur la géométrie de référence. Le fichier VTU contient les contraintes de Cauchy dans
la configuration déformée.</p>
<p>Le script <code>python/examples/hyperelastic_strip.py</code> impose une extension,
revient à la longueur initiale puis recharge la bande. Pour une extension homogène avec
faces latérales libres, les étirements transversal et hors plan sont égaux. Le test
<code>python/tests/test_hyperelastic_plane.py</code> résout cette équation scalaire
indépendamment du solveur et compare à chaque étape la réaction, l’énergie stockée,
le déterminant et l’étirement d’épaisseur. La décharge complète ramène l’énergie à zéro.
Cette vérification analytique ne mesure ni la convergence spatiale sur un champ hétérogène
ni l’accord avec une expérience.</p>
<p>Une rotation rigide ne doit produire ni contrainte ni énergie. Quand les déplacements
imposés contiennent une grande translation commune, leur arrondi peut masquer la déformation.
Le solveur vérifie les écarts imposés sur les arêtes et estime leur effet sur les contraintes
à l’aide de la tangente. Il contrôle aussi la distorsion à partir des déplacements nodaux.
Il peut refuser un état proche d’un mouvement rigide si la précision est insuffisante.
Ces contrôles locaux ne bornent pas l’erreur globale de la solution.</p></section>
{tie2d_nonaffine(d)}
{exploratory_studies(d)}
<section id="limites"><h2>Limites générales</h2>
<ul>
<li>La plasticité de von Mises avec écrouissage isotrope est disponible en petites
déformations sur triangles en contraintes planes et sur tétraèdres. Les études de plasticité
chiffrées dans cet article portent sur le point matériel et la barre. Le pilotage Python
permet aussi d’importer des maillages Gmsh ASCII. En régime cyclique J2, un incrément
plastique positif trop petit pour faire progresser la déformation plastique cumulée est
accepté comme plateau d’arrondi seulement si la contrainte projetée reste dans la tolérance
d’essai élastique, à l’échelle du minimum de la contrainte et de la limite courante ; il
conserve l’état, projette la contrainte sur la surface de charge et reprend l’écoulement dès
que l’incrément devient représentable, sinon le moteur refuse. La variable <code>p</code> désigne la déformation plastique équivalente cumulée, sans dimension, et non une pression.
Dans les essais à <code>p ≥ 10</code>, les refus <code>Validation</code>, observés même sans pression hydrostatique,
sont sporadiques à <code>p = 10</code> et plus fréquents aux valeurs supérieures testées.
Dans l’essai à <code>p ≈ 1</code> avec des incréments de <code>2e-18</code>, l’arrondi surestime la dissipation cumulée.
Ces deux effets préexistent au correctif. L’effet de la tangente élastique au plateau sur la convergence globale de Newton reste à mesurer.</li>
<li>Couplage thermique stationnaire unidirectionnel limité aux T3 en contraintes planes, avec un ou plusieurs matériaux isotropes par élément et leur propre dilatation α ; rien en 3D, en transitoire ni en retour thermique.</li>
<li>T3 et T4 rigides en flexion et proches du verrouillage quand ν approche un demi ; aucun estimateur d'erreur.</li>
<li>Maillages structurés pour les études de convergence ; rien sur les singularités ni les maillages très distordus.</li>
<li>Assemblage, contraintes et écriture séquentiels ; LDLᵀ monofil.</li>
<li>Temps sur machine chargée, souvent un seul essai : ni référence de performance, ni loi d'échelle.</li>
<li>Le contact de la barre utilise des butées sans frottement. Le frottement de
Coulomb concerne des nœuds de triangles ou de tétraèdres élastiques en petites
déformations contre un plan horizontal rigide. Les appuis doivent stabiliser la
structure même lorsque tous les contacts sont ouverts. Le contact entre surfaces
déformables reste hors du modèle.</li>
<li>En grandes déformations, l’ordre de quadrature du travail concerne la barre seule.
Le modèle néo-hookéen compressible sur triangles en contraintes planes et sur tétraèdres est réversible.
Il exclut plasticité, endommagement, thermique, dynamique et contact.</li>
<li>Endommagement cohésif : barre unidimensionnelle en petites déformations avec une seule interface fixe en mode I, loi bilinéaire adoucissante et décharges sécantes ; stabilité sous déplacement seulement avec rejet du snap-back, aucune propagation spatiale, aucun champ d'endommagement réparti, ni plasticité, viscosité, dynamique ou thermique.</li>
<li>Dynamique : vibration longitudinale du premier mode libre d'une barre homogène sans amortissement ni force extérieure ; rien sur les modes supérieurs ni la réponse forcée.</li>
<li>Le module <code>reinforced/</code> {d.ref("reinforced_note")} comprend un tirant uniaxial avec endommagement de Mazars en traction. En 2D, le solveur assemble la contribution acier d’une barre élastoplastique et celle du béton sur des triangles T3, avec une loi élastique ou un endommagement de Mazars en traction. Il résout les déplacements libres par la méthode de Newton. Pour un coefficient de Poisson nul et une adhérence parfaite, les réactions, la tangente et les énergies concordent avec la référence analytique en charge et en décharge, que le volume de l’acier soit déduit localement ou uniformément. Pour certaines recharges non affines, Newton échoue même lorsqu’un équilibre existe. Ces comparaisons analytiques ne constituent pas une validation structurelle ou expérimentale.</li>
<li>La flexion 2D intégrée conserve l'empreinte historique des sources mesurées avant la correction d'itéré <code>AT2</code> spectral, sans rejeu depuis. Les archives conservent les rapports linéaires qui précèdent le correctif J2, la correction mécanique spectrale, la recherche par triplets et le classement mécanique des corrections d’arrondi. La synthèse spatiale historique <code>Ep121</code> à quatre niveaux précède le correctif J2 ; son cinquième niveau provient d’un essai direct séparé avec un autre binaire.</li>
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
        ("m2di", "environment/solver_sources_sha256"), ("m2di", "environment/solver_binary_sha256"),
        ("bend_pre_ranking", "environment/solver_sources_sha256"),
        ("bend_pre_ranking", "environment/solver_binary_sha256"),
        ("le1_pre_ranking", "environment/solver_sources_sha256"),
        ("le1_pre_ranking", "environment/solver_binary_sha256"),
        ("bilayer_pre_ranking", "environment/solver_sources_sha256"),
        ("bilayer_pre_ranking", "environment/plane_sources_sha256"),
        ("bilayer_pre_ranking", "environment/plane_binary_sha256"),
        ("thermo_pre_ranking", "environment/solver_sources_sha256"),
        ("thermo_pre_ranking", "environment/plane_sources_sha256"),
        ("thermo_pre_ranking", "environment/plane_binary_sha256"),
        ("m2di_pre_ranking", "environment/solver_sources_sha256"),
        ("m2di_pre_ranking", "environment/solver_binary_sha256"),
        ("bend_pre_triples", "environment/solver_sources_sha256"),
        ("bend_pre_triples", "environment/solver_binary_sha256"),
        ("le1_pre_triples", "environment/solver_sources_sha256"),
        ("le1_pre_triples", "environment/solver_binary_sha256"),
        ("bilayer_pre_triples", "environment/solver_sources_sha256"),
        ("bilayer_pre_triples", "environment/plane_sources_sha256"),
        ("bilayer_pre_triples", "environment/plane_binary_sha256"),
        ("thermo_pre_triples", "environment/solver_sources_sha256"),
        ("thermo_pre_triples", "environment/plane_sources_sha256"),
        ("thermo_pre_triples", "environment/plane_binary_sha256"),
        ("m2di_pre_triples", "environment/solver_sources_sha256"),
        ("m2di_pre_triples", "environment/solver_binary_sha256"),
        ("bend_pre_spectral", "environment/solver_sources_sha256"),
        ("bend_pre_spectral", "environment/solver_binary_sha256"),
        ("le1_pre_spectral", "environment/solver_sources_sha256"),
        ("le1_pre_spectral", "environment/solver_binary_sha256"),
        ("bilayer_pre_spectral", "environment/solver_sources_sha256"),
        ("bilayer_pre_spectral", "environment/plane_sources_sha256"),
        ("bilayer_pre_spectral", "environment/plane_binary_sha256"),
        ("thermo_pre_spectral", "environment/solver_sources_sha256"),
        ("thermo_pre_spectral", "environment/plane_sources_sha256"),
        ("thermo_pre_spectral", "environment/plane_binary_sha256"),
        ("m2di_pre_spectral", "environment/solver_sources_sha256"),
        ("m2di_pre_spectral", "environment/solver_binary_sha256"),
        ("bend_old", "environment/solver_sources_sha256"),
        ("bend_old", "environment/solver_binary_sha256"),
        ("le1_old", "environment/solver_sources_sha256"),
        ("le1_old", "environment/solver_binary_sha256"),
        ("bilayer_old", "environment/solver_sources_sha256"),
        ("bilayer_old", "environment/plane_sources_sha256"),
        ("bilayer_old", "environment/plane_binary_sha256"),
        ("thermo_old", "environment/solver_sources_sha256"),
        ("thermo_old", "environment/plane_sources_sha256"),
        ("thermo_old", "environment/plane_binary_sha256"),
        ("m2di_old", "environment/solver_sources_sha256"),
        ("m2di_old", "environment/solver_binary_sha256"),
        ("spatial", "protocol/historical_binary_sha256"),
        ("spatial_h8", "solver_sha256"),
        ("uncertainty", "calibration_ep134/reference_solver_sha256"),
        ("uncertainty", "solver_fingerprints/Ep121-h8-direct"),
        ("ny384", "provenance/scale_binary_sha256"),
        ("ny512", "provenance/scale_binary_sha256"),
        ("ny768", "provenance/scale_binary_sha256"),
        ("ny1024", "provenance/scale_binary_sha256"),
        ("par128", "provenance/parallel_binary_sha256"),
        ("par256", "provenance/parallel_binary_sha256"),
        ("par128", "provenance/reference_binary_sha256"),
        ("par256", "provenance/reference_binary_sha256"),
        ("t256", "environment/solver_sources_sha256"), ("thr", "environment/solver_sources_sha256"),
        ("port", "versions/sources_sha256"), ("bar", "meta/binary_sha256"),
        ("plastic", "provenance/point_sources_sha256"),
        ("plastic", "provenance/binary_sha256"),
        ("chain", "provenance/sources_sha256"),
        ("chain", "provenance/binary_sha256"),
        ("contact", "binary_sha256"), ("finite", "binary_sha256"),
        ("cohesive", "binary_sha256"),
    ]
    labels = {"environment/solver_sources_sha256": "sources", "sources_sha256": "sources",
              "catory_sources_sha256": "sources", "source/engine_matches_commit": "commit public du moteur",
              "source/binary_sha256": "binaire", "versions/sources_sha256": "sources",
              "meta/binary_sha256": "binaire", "environment/solver_binary_sha256": "binaire",
              "environment/plane_sources_sha256": "sources plan",
              "environment/thermal_sources_sha256": "sources thermique",
              "environment/plane_binary_sha256": "binaire plane",
              "environment/thermal_binary_sha256": "binaire thermal",
              "provenance/point_sources_sha256": "sources plastic",
              "provenance/binary_sha256": "binaire plastic"}
    labels_by_key = {("chain", "provenance/sources_sha256"): "sources barre",
                     ("chain", "provenance/binary_sha256"): "binaire barre",
                     ("contact", "binary_sha256"): "binaire contact",
                     ("finite", "binary_sha256"): "binaire barre hyperélastique",
                     ("cohesive", "binary_sha256"): "binaire cohésif",
                     ("spatial", "protocol/historical_binary_sha256"): "binaire historique pré-J2",
                     ("spatial_h8", "solver_sha256"): "binaire du cinquième niveau spatial",
                     ("uncertainty", "calibration_ep134/reference_solver_sha256"):
                         "binaire principal de la confrontation",
                     ("uncertainty", "solver_fingerprints/Ep121-h8-direct"):
                         "binaire isolé huit millimètres",
                     ("ny384", "provenance/scale_binary_sha256"): "binaire PCG isolé",
                     ("ny512", "provenance/scale_binary_sha256"): "binaire PCG isolé",
                     ("ny768", "provenance/scale_binary_sha256"): "binaire PCG isolé",
                     ("ny1024", "provenance/scale_binary_sha256"): "binaire PCG isolé",
                     ("par128", "provenance/parallel_binary_sha256"): "binaire prototype parallèle",
                     ("par256", "provenance/parallel_binary_sha256"): "binaire prototype parallèle",
                     ("par128", "provenance/reference_binary_sha256"): "binaire référence séquentielle",
                     ("par256", "provenance/reference_binary_sha256"): "binaire référence séquentielle"}
    rows = [[f"<code>{esc(SOURCES[k][0])}</code>",
             labels_by_key.get((k, p), labels.get(p, p)),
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
            '<p>Après le correctif de plasticité J2, les mesures linéaires de flexion, LE1,'
            ' bicouche et thermoélastique ont été rejouées ; leurs rapports antérieurs sont'
            ' archivés et conservés comme documents historiques.'
            ' Ces quatre mesures portent l’empreinte historique des sources <code>plane/src/</code> et'
            ' <code>fem/</code> antérieure à la correction d’itéré <code>AT2</code> spectral, sans rejeu depuis ;'
            ' les mesures bicouche et thermoélastique portent aussi l’empreinte des sources thermiques'
            ' de la publication quarante : <code>thermal/src/</code> a ensuite évolué en publications'
            ' quarante-quatre et quarante-cinq (stages un à trois, PCG multithread), sans rejeu de ces'
            ' deux mesures.'
            ' L’étude spatiale <code>Ep121</code> à quatre niveaux reste, elle, une mesure historique pré-J2,'
            ' rattachée au binaire historique indiqué ci-dessous ; son cinquième niveau à huit millimètres'
            ' provient d’un essai direct séparé avec un autre binaire, également indiqué ci-dessous.</p>'
            + table("Empreinte (début) de la construction mesurée", ["fichier", "nature", "SHA"], rows)
            + table("Environnement de l'échelle 3D", ["élément", "version"], env, d.ref("s3d")) + refresh
            + "</section>")
    items = "".join(
        f'<li id="src-{k}" data-kind="{kind}"><span class="ref">[{i}]</span> '
        f'<code>{esc(SOURCES[k][0])}</code><br>{KIND_LABELS[kind]} : '
        f"<code>{esc(SOURCES[k][1])}</code></li>"
        for i, k in enumerate(d.used, 1)
        for kind in (source_kind(k),)
    )
    return head + f"""<section id="sources"><h2>Sources des chiffres</h2>
<p>Chemins relatifs à la racine du dépôt Catory. Chaque entrée distingue trois statuts : le
<strong>rejeu sur copie vierge (fichier distinct)</strong> écrit dans un chemin séparé
(<code>*.new.json</code>, <code>*-replay.json</code>, <code>integrated.json</code>,
<code>fit.json</code>, <code>NEW.json</code> ou <code>/tmp/cohesive.json</code>) ou exécute une
vérification sans écraser les fichiers de référence du dépôt (et les suites <code>unittest</code> qui
vérifient un rapport relisent la référence versionnée, jamais le fichier <code>.new.json</code>) ; la
<strong>commande historique figée</strong> documente une révision, une campagne antérieure ou des
sorties externes (sortie redirigée vers un fichier distinct pour éviter tout écrasement, sans inviter à
rejouer les campagnes gelées) ; l'<strong>archive non rejouable</strong> regroupe les rapports
historiques, manifestes et preuves compactes conservés sans relance.
<code>$W</code> désigne le binaire témoin, construit comme décrit dans
<code>perf/pcg/README.md</code>. Pour la seconde campagne du cube, la révision publique de référence
est <code>3faf77e</code> (indiquée dans <code>solid/validation/scale3d/README.md</code>) ; sur une
version plus récente, la même commande mesure le moteur installé dans un fichier distinct.</p><ul class="sources">{items}</ul></section>"""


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
.mark.s1{fill:var(--s1)}.mark.s2{fill:var(--s2)}.arrow{fill:var(--soft)}.shade{fill:var(--s1);opacity:.12}
code,pre{font-size:.85em;overflow-wrap:anywhere}pre{white-space:pre-wrap}.sources{list-style:none;padding:0}
@media print{:root{--bg:#fff;--ink:#000;--soft:#333;--rule:#bbb;--s1:#1a5fb4;--s2:#a8430f}
body{max-width:none;font-size:10pt;padding:0}figure,tr,.eq{break-inside:avoid}h2,h3,caption{break-after:avoid}
.scroll{overflow:visible}table{font-size:7.5pt}a{color:inherit}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def chain_chart(ident, cycles):
    """Force-déplacement des deux cycles, avec flèches et inversions."""
    series = []
    for name, steps in cycles:
        xs = [step["engine"]["displacement_m"] * 1e3 for step in steps]
        ys = [step["engine"]["force_N"] / 1e3 for step in steps]
        series.append((name, xs, ys))
    height, left, right, top, bottom = 340, 74, 620, 26, 270
    all_x = [x for _, xs, _ in series for x in xs]
    all_y = [y for _, _, ys in series for y in ys]
    xlo, xhi = min(all_x), max(all_x)
    ylo, yhi = min(all_y), max(all_y)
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
                f'déplacement imposé D (mm)</text>'
                f'<text transform="translate(14 {(top + bottom) / 2:.0f}) rotate(-90)" '
                f'text-anchor="middle">effort N (kN)</text>')
    for index, (name, xs, ys) in enumerate(series, 1):
        line = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
        body.append(f'<polyline class="line s{index}" points="{line}"/>')
        for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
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
        for step_index, (x, y) in enumerate(zip(xs, ys), 1):
            cx, cy = px(x), py(y)
            if index == 1:
                mark = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" class="mark s1"'
                tag = "circle"
            else:
                mark = f'<rect x="{cx - 4:.1f}" y="{cy - 4:.1f}" width="8" height="8" class="mark s2"'
                tag = "rect"
            body.append(f'{mark} data-y="{y!r}"><title>{esc(name)}, pas {step_index} : '
                        f'{short(y)} kN à {short(x)} mm</title></{tag}>')
    return figure(
        ident,
        "Effort calculé en fonction du déplacement imposé",
        "Effort calculé au nœud droit pour le cycle de référence "
        "à sept pas et le trajet hétérogène à huit pas. Les flèches suivent l’ordre "
        "des pas. Seul le premier trajet revient à son point de départ.",
        "".join(body), height, ["cycle_reference", "cycle_deux_sections"], True)


def chain(d):
    try:
        return _chain(d)
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise SystemExit("les résultats de la barre ne soutiennent plus cette phrase : "
                         + repr(exc))


def _chain(d):
    key = "chain"
    raw = d.data(key)

    def num(value, where):
        claim(isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value), where + " : nombre fini attendu")
        return float(value)

    def close(a, b, where, rel=1e-9, abs_tol=1e-8):
        a, b = num(a, where), num(b, where)
        claim(abs(a - b) <= abs_tol + rel * max(abs(a), abs(b)),
              f"{where} : {a!r} et {b!r} doivent coïncider")

    def close_error(a, b, where):
        a, b = num(a, where), num(b, where)
        claim(abs(a - b) <= 1e-14 + 1e-6 * max(abs(a), abs(b)),
              f"{where} : écart normalisé {a!r} contre {b!r}")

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
            claim(math.isfinite(node), where + " : nombre fini attendu")
        else:
            claim(False, where + " : type JSON inattendu")

    claim(isinstance(raw, dict), "le rapport de la barre est un objet JSON")
    for field in ("study", "verdict", "passed", "failures", "issues", "units",
                  "thresholds", "cases", "case_summary", "summary",
                  "refinements", "refinement_summary", "provenance"):
        claim(field in raw, f"le rapport de la barre contient le champ {field}")
    finite(raw, key)
    claim(raw["study"] == "barre_ef_elastoplastique_en_serie",
          "l'étude porte sur la barre EF élastoplastique en série")
    claim(raw["verdict"] == "PASS" and raw["passed"] is True
          and raw["failures"] == [] and raw["issues"] == [],
          "la validation de la barre réussit sans échec ni alerte")
    claim(raw["units"] == {"area": "m^2", "energy": "J", "force": "N",
                           "length": "m", "stiffness": "N/m", "strain": "1",
                           "stress": "Pa"},
          "les unités de la barre sont SI")
    claim(raw["thresholds"] == CHAIN_THRESHOLDS,
          "les seuils du rapport de la barre correspondent au banc")
    prov = raw["provenance"]
    claim(isinstance(prov, dict) and set(prov) == {
        "binary", "binary_sha256", "blood_version", "commands",
        "python_version", "sources", "sources_sha256"},
        "la provenance de la barre est complète")
    claim(prov["binary"] == "plastic/build/plastic",
          "la provenance de la barre désigne le binaire plastic")
    for field in ("binary_sha256", "sources_sha256"):
        claim(isinstance(prov[field], str)
              and re.fullmatch("[0-9a-f]{64}", prov[field]) is not None,
              f"empreinte {field} de la barre")
    point = d.data("plastic")["provenance"]
    claim(prov["sources_sha256"] == point["point_sources_sha256"]
          and prov["binary_sha256"] == point["binary_sha256"]
          and "0" * 64 not in (prov["sources_sha256"], prov["binary_sha256"]),
          "la barre et le point partagent le même moteur")
    claim(prov["commands"] == CHAIN_COMMANDS,
          "les commandes de provenance de la barre concordent")
    claim(prov["sources"] == CHAIN_SOURCES,
          "les sources Blood de la barre concordent")
    for field in ("blood_version", "python_version"):
        claim(isinstance(prov[field], str) and prov[field],
              field + " de la barre renseignée")

    cases = raw["cases"]
    claim(isinstance(cases, list) and len(cases) == len(CHAIN_CASE_NAMES)
          and [case.get("name") for case in cases] == list(CHAIN_CASE_NAMES),
          "les sept cas de la barre sont présents dans l'ordre attendu")
    by_name = {case["name"]: case for case in cases}
    scale_keys = {"force_N", "displacement_m", "position_m", "strain",
                  "stress_Pa", "element_tangent_Pa", "tangent_N_m", "energy_J"}
    element_keys = {"element", "strain", "stress_Pa", "eps_p", "alpha",
                    "yield_Pa", "tangent_Pa", "stored_energy_J",
                    "step_dissipation_J", "cumulative_dissipation_J",
                    "force_N", "regime"}
    balance_keys = {"direct_trapezoid_increment_J", "engine_balance_gap_J",
                    "engine_stored_plus_dissipated_J", "engine_trapezoid_work_J",
                    "engine_vs_exact_work_J", "exact_segmented_increment_J",
                    "exact_segmented_work_J", "trapezoid_exact",
                    "trapezoid_increment_gap_J"}
    max_by_case = {}
    for case in cases:
        name = case["name"]
        for field in ("name", "description", "displacements_m", "elements",
                      "materials", "expect_trapezoid_exact",
                      "require_trapezoid_mismatch", "reference_method",
                      "scales", "steps", "metrics", "newton",
                      "reference_identities_exact", "step_count",
                      "max_abs_trapezoid_increment_gap_J"):
            claim(field in case, f"{name} : champ {field} présent")
        claim(isinstance(case["description"], str) and case["description"],
              f"{name} : description renseignée")
        claim(case["reference_method"] == CHAIN_REFERENCE_METHOD,
              f"{name} : méthode de référence exacte")
        claim(case["reference_identities_exact"] is True,
              f"{name} : identités rationnelles exactes")
        claim(case["scales"] == by_name["cycle_reference"]["scales"]
              if name in ("cycle_reference_grossier", "cycle_reference_subdivise",
                          "extrema_subdivise")
              else isinstance(case["scales"], dict), f"{name} : échelles")
        scales = case["scales"]
        claim(isinstance(scales, dict) and set(scales) == scale_keys,
              f"{name} : clés d'échelles complètes")
        for field in scale_keys:
            claim(num(scales[field], name + "/" + field) > 0,
                  f"{name} : échelle {field} positive")
        materials = case["materials"]
        claim(isinstance(materials, list) and len(materials) == 2
              and all(isinstance(m, dict) and {"name", "young_Pa",
              "initial_yield_Pa", "hardening_Pa"} <= set(m) for m in materials),
              f"{name} : deux matériaux complets")
        material_map = {}
        for m in materials:
            claim(isinstance(m["name"], str) and m["name"] not in material_map,
                  f"{name} : matériau nommé une fois")
            for field in ("young_Pa", "initial_yield_Pa", "hardening_Pa"):
                claim(num(m[field], name + "/" + field) > 0,
                      f"{name} : matériau strictement positif")
            material_map[m["name"]] = m
        elements_meta = case["elements"]
        claim(isinstance(elements_meta, list) and len(elements_meta) == 2,
              f"{name} : deux éléments")
        for index, element in enumerate(elements_meta):
            claim(isinstance(element, dict)
                  and {"length_m", "area_m2", "material"} <= set(element),
                  f"{name} : élément {index} complet")
            claim(num(element["length_m"], name) > 0
                  and num(element["area_m2"], name) > 0
                  and element["material"] in material_map,
                  f"{name} : élément {index} valide")
        x_positions = [0.0]
        for element in elements_meta:
            x_positions.append(x_positions[-1] + element["length_m"])
        displacements = case["displacements_m"]
        steps = case["steps"]
        claim(isinstance(displacements, list) and isinstance(steps, list)
              and len(displacements) == len(steps) == case["step_count"]
              and len(steps) > 0, f"{name} : pas et cibles cohérents")
        for target in displacements:
            num(target, name + " cible")
        previous = {"force": 0.0, "displacement": 0.0, "stored": 0.0,
                    "exact_work": 0.0, "engine_trapezoid": 0.0,
                    "direct_work": 0.0}
        previous_alpha = [0.0, 0.0]
        errors_max = {metric: 0.0 for metric in CHAIN_ERROR_KEYS}
        mismatch_total = 0
        iterations_per_step = []
        residual_max = 0.0
        trapezoid_gaps = []
        vertex_mismatch = 0
        for index, step in enumerate(steps):
            where = f"{name}/pas {index + 1}"
            for field in ("step", "reference", "engine", "errors_scaled",
                          "equilibrium", "work_balance", "regime_matches",
                          "regime_mismatch_count"):
                claim(field in step, where + " : champ " + field + " présent")
            claim(step["step"] == index + 1, where + " : numérotation")
            engine, ref = step["engine"], step["reference"]
            for field in ("step", "displacement_m", "iterations", "residual_N",
                          "force_N", "reaction_left_N", "tangent_N_m",
                          "stored_energy_J", "step_dissipation_J",
                          "cumulative_dissipation_J", "trapezoid_work_J",
                          "nodes", "elements"):
                claim(field in engine, where + " : moteur complet")
            for field in ("step", "displacement_m", "force_N", "reaction_left_N",
                          "tangent_N_m", "stored_energy_J",
                          "step_dissipation_J", "cumulative_dissipation_J",
                          "trapezoid_work_J", "exact_segmented_work_J",
                          "direct_trapezoid_increment_J",
                          "exact_work_increment_J",
                          "trapezoid_increment_gap_J", "trapezoid_exact_at_step",
                          "work_segments", "nodes", "elements",
                          "reference_work_identity_exact", "yield_boundary"):
                claim(field in ref, where + " : référence complète")
            claim(engine["step"] == index + 1 and ref["step"] == index + 1,
                  where + " : numéros de pas")
            target = displacements[index]
            close(ref["displacement_m"], target, where + " cible référence")
            close(engine["displacement_m"], target, where + " cible moteur")
            claim(ref["reference_work_identity_exact"] is True,
                  where + " : identité rationnelle exacte")
            force = num(ref["force_N"], where)
            close(ref["reaction_left_N"], -force, where + " réaction référence")
            close(engine["reaction_left_N"], -engine["force_N"],
                  where + " réaction moteur", abs_tol=1e-6)
            close(engine["force_N"], force, where + " effort",
                  rel=1e-6, abs_tol=1e-6)
            # Nœuds et équilibre de série.
            claim(isinstance(engine["nodes"], list) and len(engine["nodes"]) == 3
                  and isinstance(ref["nodes"], list) and len(ref["nodes"]) == 3,
                  where + " : trois nœuds")
            for side, nodes in (("moteur", engine["nodes"]),
                                ("référence", ref["nodes"])):
                for node_index, node in enumerate(nodes):
                    claim(isinstance(node, dict)
                          and node.get("node") == node_index,
                          where + " : nœud ordonné")
                    close(node["x_m"], x_positions[node_index],
                          where + f" position {side}")
                close(nodes[0]["u_m"], 0.0, where + f" u0 {side}")
                close(nodes[-1]["u_m"], target, where + f" u bout {side}")
            claim(isinstance(engine["elements"], list)
                  and len(engine["elements"]) == 2
                  and isinstance(ref["elements"], list)
                  and len(ref["elements"]) == 2,
                  where + " : deux éléments")
            for side, records, node_source in (
                    ("moteur", engine["elements"], engine["nodes"]),
                    ("référence", ref["elements"], ref["nodes"])):
                for element_index, record in enumerate(records):
                    tag = where + f" élément {element_index} {side}"
                    claim(isinstance(record, dict)
                          and set(record) == element_keys
                          and record["element"] == element_index,
                          tag + " : enregistrement complet")
                    meta = elements_meta[element_index]
                    mat = material_map[meta["material"]]
                    length = num(meta["length_m"], tag)
                    area = num(meta["area_m2"], tag)
                    young = num(mat["young_Pa"], tag)
                    yield0 = num(mat["initial_yield_Pa"], tag)
                    hardening = num(mat["hardening_Pa"], tag)
                    stress = num(record["stress_Pa"], tag)
                    eps_p = num(record["eps_p"], tag)
                    alpha = num(record["alpha"], tag)
                    regime = record["regime"]
                    claim(regime in ("elastic", "plastic"), tag + " : régime")
                    volume = length * area
                    close(record["force_N"], area * stress, tag + " effort")
                    close(record["strain"], eps_p + stress / young,
                          tag + " déformation")
                    close(record["yield_Pa"], yield0 + hardening * alpha,
                          tag + " limite courante")
                    expected_tangent = (young if regime == "elastic"
                                        else young * hardening / (young + hardening))
                    close(record["tangent_Pa"], expected_tangent, tag + " tangente")
                    close(record["stored_energy_J"],
                          volume * (stress * stress / (2.0 * young)
                                    + 0.5 * hardening * alpha * alpha),
                          tag + " énergie stockée")
                    close(record["step_dissipation_J"],
                          volume * yield0 * (alpha - previous_alpha[element_index]),
                          tag + " dissipation incrémentale")
                    close(record["cumulative_dissipation_J"],
                          volume * yield0 * alpha, tag + " dissipation cumulée")
                    tolerance = 1e-8 * max(abs(record["yield_Pa"]), 1.0) + 1e-6
                    if regime == "plastic":
                        close(abs(abs(stress) - record["yield_Pa"]), 0.0,
                              tag + " contrainte au seuil", abs_tol=tolerance)
                    else:
                        claim(abs(stress) <= record["yield_Pa"] + tolerance,
                              tag + " contrainte élastique sous le seuil")
                    delta = node_source[element_index + 1]["u_m"] \
                        - node_source[element_index]["u_m"]
                    close(delta / length, record["strain"], tag + " déformation nodale")
            for element_index in range(2):
                close(engine["elements"][element_index]["force_N"],
                      force, where + " effort interne moteur", abs_tol=1e-6)
                close(ref["elements"][element_index]["force_N"],
                      force, where + " effort interne référence", abs_tol=1e-6)
                claim(engine["elements"][element_index]["regime"]
                      == ref["elements"][element_index]["regime"],
                      where + " : régime identique")
                close(engine["elements"][element_index]["force_N"],
                      ref["elements"][element_index]["force_N"],
                      where + " effort élément", abs_tol=1e-6)
            matches = step["regime_matches"]
            claim(isinstance(matches, list) and matches == [True, True]
                  and step["regime_mismatch_count"] == 0,
                  where + " : régimes concordants")
            mismatch_total += step["regime_mismatch_count"]
            # Écarts normalisés recalculés comme dans measure.py.
            errors = {}
            errors["displacement_error_scaled"] = abs(
                engine["displacement_m"] - ref["displacement_m"]
            ) / scales["displacement_m"]
            errors["force_error_scaled"] = abs(
                engine["force_N"] - ref["force_N"]) / scales["force_N"]
            errors["reaction_error_scaled"] = abs(
                engine["reaction_left_N"] - ref["reaction_left_N"]
            ) / scales["force_N"]
            errors["tangent_stiffness_error_scaled"] = abs(
                engine["tangent_N_m"] - ref["tangent_N_m"]
            ) / scales["tangent_N_m"]
            errors["stored_energy_error_scaled"] = abs(
                engine["stored_energy_J"] - ref["stored_energy_J"]
            ) / scales["energy_J"]
            errors["step_dissipation_error_scaled"] = abs(
                engine["step_dissipation_J"] - ref["step_dissipation_J"]
            ) / scales["energy_J"]
            errors["cumulative_dissipation_error_scaled"] = abs(
                engine["cumulative_dissipation_J"]
                - ref["cumulative_dissipation_J"]) / scales["energy_J"]
            errors["trapezoid_work_error_scaled"] = abs(
                engine["trapezoid_work_J"] - ref["trapezoid_work_J"]
            ) / scales["energy_J"]
            engine_state = (engine["stored_energy_J"]
                            + engine["cumulative_dissipation_J"])
            errors["exact_work_error_scaled"] = abs(
                engine_state - ref["exact_segmented_work_J"]
            ) / scales["energy_J"]
            node_x_error = max(abs(a["x_m"] - b["x_m"])
                               for a, b in zip(engine["nodes"], ref["nodes"]))
            node_u_error = max(abs(a["u_m"] - b["u_m"])
                               for a, b in zip(engine["nodes"], ref["nodes"]))
            errors["node_x_error_scaled"] = node_x_error / scales["position_m"]
            errors["node_displacement_error_scaled"] = (
                node_u_error / scales["displacement_m"])
            errors["interface_displacement_error_scaled"] = abs(
                engine["nodes"][1]["u_m"] - ref["nodes"][1]["u_m"]
            ) / scales["displacement_m"]
            element_errors = {}
            for label, field, scale in (
                    ("strain", "strain", "strain"),
                    ("stress", "stress_Pa", "stress_Pa"),
                    ("eps_p", "eps_p", "strain"),
                    ("alpha", "alpha", "strain"),
                    ("yield", "yield_Pa", "stress_Pa"),
                    ("tangent", "tangent_Pa", "element_tangent_Pa"),
                    ("stored_energy", "stored_energy_J", "energy_J"),
                    ("step_dissipation", "step_dissipation_J", "energy_J"),
                    ("cumulative_dissipation", "cumulative_dissipation_J", "energy_J"),
                    ("force", "force_N", "force_N")):
                element_errors[label] = max(
                    abs(a[field] - b[field])
                    for a, b in zip(engine["elements"], ref["elements"])
                ) / scales[scale]
            for label, value in element_errors.items():
                errors["element_" + label + "_error_scaled"] = value
            reaction_balance = abs(
                engine["reaction_left_N"] + engine["force_N"]) / scales["force_N"]
            element_balances = [
                abs(engine["elements"][0]["force_N"]
                    + engine["reaction_left_N"]) / scales["force_N"],
                abs(engine["elements"][-1]["force_N"]
                    - engine["force_N"]) / scales["force_N"],
                abs(engine["elements"][0]["force_N"]
                    - engine["elements"][1]["force_N"]) / scales["force_N"],
            ]
            element_balance = max(element_balances)
            residual_scale = max(abs(ref["force_N"]), abs(previous["force"]), 1.0)
            newton_residual = engine["residual_N"] / residual_scale
            errors["equilibrium_reaction_error_scaled"] = reaction_balance
            errors["equilibrium_element_error_scaled"] = element_balance
            errors["newton_residual_error_scaled"] = newton_residual
            sum_stored = sum(e["stored_energy_J"] for e in engine["elements"])
            sum_step = sum(e["step_dissipation_J"] for e in engine["elements"])
            sum_cum = sum(e["cumulative_dissipation_J"] for e in engine["elements"])
            errors["element_sum_consistency_error_scaled"] = max(
                abs(sum_stored - engine["stored_energy_J"]),
                abs(sum_step - engine["step_dissipation_J"]),
                abs(sum_cum - engine["cumulative_dissipation_J"]),
            ) / scales["energy_J"]
            claim(set(errors) == set(CHAIN_ERROR_KEYS)
                  and set(step["errors_scaled"]) == set(CHAIN_ERROR_KEYS),
                  where + " : clés d'écarts complètes")
            for metric in CHAIN_ERROR_KEYS:
                close_error(step["errors_scaled"][metric], errors[metric],
                            where + " " + metric)
                claim(errors[metric] <= CHAIN_THRESHOLDS[metric],
                      where + " : " + metric + " sous le seuil")
                errors_max[metric] = max(errors_max[metric], errors[metric])
            equilibrium = step["equilibrium"]
            claim(isinstance(equilibrium, dict)
                  and set(equilibrium) == {"reaction_balance_scaled",
                  "element_balance_scaled", "newton_residual_scaled",
                  "residual_scale_N"}, where + " : équilibre complet")
            close(equilibrium["reaction_balance_scaled"], reaction_balance,
                  where + " bilan réaction")
            close(equilibrium["element_balance_scaled"], element_balance,
                  where + " bilan éléments")
            close(equilibrium["newton_residual_scaled"], newton_residual,
                  where + " résidu Newton")
            close(equilibrium["residual_scale_N"], residual_scale,
                  where + " échelle résidu")
            # Travail segmenté et trapèze.
            direct_increment = ((previous["force"] + force)
                                * (target - previous["displacement"]) / 2.0)
            close(ref["direct_trapezoid_increment_J"], direct_increment,
                  where + " incrément trapèze direct")
            segments = ref["work_segments"]
            claim(isinstance(segments, list), where + " : segments")
            exact_increment = 0.0
            cursor_d, cursor_f = previous["displacement"], previous["force"]
            direction = target - previous["displacement"]
            for seg_index, segment in enumerate(segments):
                tag = where + f" segment {seg_index}"
                claim(isinstance(segment, dict)
                      and set(segment) == {"displacement_start_m",
                      "displacement_end_m", "force_start_N", "force_end_N", "work_J"},
                      tag + " : champs complets")
                d_start = num(segment["displacement_start_m"], tag)
                d_end = num(segment["displacement_end_m"], tag)
                f_start = num(segment["force_start_N"], tag)
                f_end = num(segment["force_end_N"], tag)
                close(d_start, cursor_d, tag + " début")
                close(f_start, cursor_f, tag + " effort début")
                if direction != 0:
                    claim((d_end - d_start) * direction >= -1e-18,
                          tag + " : sens du chargement")
                expected_work = (f_start + f_end) * (d_end - d_start) / 2.0
                close(segment["work_J"], expected_work, tag + " travail")
                exact_increment += segment["work_J"]
                cursor_d, cursor_f = d_end, f_end
            close(cursor_d, target, where + " fin des segments")
            close(cursor_f, force, where + " effort final des segments")
            close(ref["exact_work_increment_J"], exact_increment,
                  where + " travail segmenté incrémental")
            gap = ref["direct_trapezoid_increment_J"] - ref["exact_work_increment_J"]
            close(ref["trapezoid_increment_gap_J"], gap,
                  where + " écart incrémental")
            claim(isinstance(ref["trapezoid_exact_at_step"], bool)
                  and ref["trapezoid_exact_at_step"] == (abs(gap) <= 1e-12),
                  where + " : marque trapèze exact")
            close(ref["exact_segmented_work_J"],
                  previous["exact_work"] + ref["exact_work_increment_J"],
                  where + " travail segmenté cumulé")
            close(ref["trapezoid_work_J"],
                  previous["direct_work"] + direct_increment,
                  where + " cumul trapèze direct")
            close(engine["trapezoid_work_J"],
                  previous["engine_trapezoid"]
                  + (engine["force_N"] + previous.get("engine_force", 0.0))
                  * (engine["displacement_m"] - previous.get("engine_displacement", 0.0))
                  / 2.0, where + " cumul trapèze moteur", abs_tol=1e-6)
            close(ref["exact_segmented_work_J"],
                  ref["stored_energy_J"] + ref["cumulative_dissipation_J"],
                  where + " travail exact = stockée + dissipée", abs_tol=1e-7)
            close(ref["exact_work_increment_J"],
                  ref["stored_energy_J"] - previous["stored"]
                  + ref["step_dissipation_J"],
                  where + " incrément exact = Δstockée + dissipée", abs_tol=1e-7)
            balance = step["work_balance"]
            claim(isinstance(balance, dict) and set(balance) == balance_keys,
                  where + " : bilan de travail complet")
            expected_balance = {
                "direct_trapezoid_increment_J": direct_increment,
                "exact_segmented_increment_J": ref["exact_work_increment_J"],
                "trapezoid_increment_gap_J": gap,
                "trapezoid_exact": ref["trapezoid_exact_at_step"],
                "engine_trapezoid_work_J": engine["trapezoid_work_J"],
                "engine_stored_plus_dissipated_J": engine_state,
                "engine_balance_gap_J": engine["trapezoid_work_J"] - engine_state,
                "exact_segmented_work_J": ref["exact_segmented_work_J"],
                "engine_vs_exact_work_J": engine_state - ref["exact_segmented_work_J"],
            }
            for field, expected in expected_balance.items():
                if isinstance(expected, bool):
                    claim(balance[field] is expected, where + " bilan " + field)
                else:
                    close(balance[field], expected, where + " bilan " + field,
                          abs_tol=1e-7)
            claim(isinstance(ref["yield_boundary"], bool),
                  where + " : marque de seuil booléenne")
            expected_boundary = any(
                record["regime"] == "elastic"
                and abs(abs(record["stress_Pa"]) - record["yield_Pa"])
                <= 1e-9 * max(abs(record["yield_Pa"]), 1.0)
                for record in ref["elements"])
            claim(ref["yield_boundary"] == expected_boundary,
                  where + " : seuil de plasticité cohérent")
            iterations_per_step.append(engine["iterations"])
            residual_max = max(residual_max, newton_residual)
            trapezoid_gaps.append(abs(gap))
            previous = {
                "force": force, "displacement": target,
                "stored": ref["stored_energy_J"],
                "exact_work": ref["exact_segmented_work_J"],
                "engine_trapezoid": engine["trapezoid_work_J"],
                "direct_work": ref["trapezoid_work_J"],
                "engine_force": engine["force_N"],
                "engine_displacement": engine["displacement_m"],
            }
            previous_alpha = [record["alpha"] for record in ref["elements"]]
        metrics = case["metrics"]
        expected_metrics = dict(errors_max)
        expected_metrics["iterations_max"] = max(iterations_per_step)
        expected_metrics["max_newton_residual_scaled"] = residual_max
        expected_metrics["regime_mismatch_count"] = mismatch_total
        claim(set(metrics) == set(expected_metrics),
              f"{name} : clés de métriques complètes")
        for field, expected in expected_metrics.items():
            close(metrics[field], expected, f"{name} : métrique {field}")
        newton = case["newton"]
        claim(isinstance(newton, dict)
              and set(newton) == {"iterations_per_step", "max_iterations",
              "max_residual_scaled", "all_converged"},
              f"{name} : newton complet")
        claim(newton["iterations_per_step"] == iterations_per_step,
              f"{name} : itérations par pas")
        claim(newton["max_iterations"] == max(iterations_per_step)
              and newton["max_iterations"] <= CHAIN_THRESHOLDS["iterations_max"],
              f"{name} : itérations maximales")
        close(newton["max_residual_scaled"], residual_max,
              f"{name} : résidu Newton maximal")
        claim(newton["all_converged"] is True
              and residual_max <= CHAIN_THRESHOLDS["newton_residual_error_scaled"],
              f"{name} : convergence Newton")
        max_gap = max(trapezoid_gaps)
        close(case["max_abs_trapezoid_increment_gap_J"], max_gap,
              f"{name} : écart trapèze maximal")
        if case["require_trapezoid_mismatch"] is True:
            claim(max_gap >= CHAIN_THRESHOLDS["trapezoid_mismatch_min_J"],
                  f"{name} : écart trapèze attendu")
        max_by_case[name] = max_gap
        if "subdivision_of" in case:
            source = by_name.get(case["subdivision_of"])
            claim(source is not None, f"{name} : cas source présent")
            vertices = case.get("vertex_steps")
            source_vertices = case.get("source_vertex_steps")
            claim(isinstance(vertices, list) and isinstance(source_vertices, list)
                  and len(vertices) == len(source_vertices) and vertices
                  and all(isinstance(v, int) and 1 <= v <= len(steps) for v in vertices)
                  and all(isinstance(v, int) and 1 <= v <= len(source["steps"])
                          for v in source_vertices),
                  f"{name} : sommets de subdivision")
            invariant = case.get("subdivision_invariance")
            claim(isinstance(invariant, dict)
                  and invariant.get("source_case") == case["subdivision_of"]
                  and invariant.get("vertex_steps") == vertices
                  and invariant.get("source_vertex_steps") == source_vertices,
                  f"{name} : en-tête d'invariance")
            gaps = {field: 0.0 for field in (
                "force_gap_scaled", "displacement_gap_scaled",
                "node_position_gap_scaled", "stress_gap_scaled", "state_gap_scaled",
                "tangent_gap_scaled", "energy_gap_scaled")}
            subdivision_mismatch = 0
            trapezoid_gap = 0.0
            source_scales = source["scales"]
            for vertex, source_vertex in zip(vertices, source_vertices):
                fine_engine = steps[vertex - 1]["engine"]
                coarse_engine = source["steps"][source_vertex - 1]["engine"]
                gaps["force_gap_scaled"] = max(
                    gaps["force_gap_scaled"],
                    abs(fine_engine["force_N"] - coarse_engine["force_N"])
                    / source_scales["force_N"],
                    abs(fine_engine["reaction_left_N"]
                        - coarse_engine["reaction_left_N"])
                    / source_scales["force_N"])
                gaps["displacement_gap_scaled"] = max(
                    gaps["displacement_gap_scaled"],
                    abs(fine_engine["displacement_m"]
                        - coarse_engine["displacement_m"])
                    / source_scales["displacement_m"])
                for fine_node, coarse_node in zip(fine_engine["nodes"],
                                                  coarse_engine["nodes"]):
                    gaps["displacement_gap_scaled"] = max(
                        gaps["displacement_gap_scaled"],
                        abs(fine_node["u_m"] - coarse_node["u_m"])
                        / source_scales["displacement_m"])
                    gaps["node_position_gap_scaled"] = max(
                        gaps["node_position_gap_scaled"],
                        abs(fine_node["x_m"] - coarse_node["x_m"])
                        / source_scales["position_m"])
                gaps["tangent_gap_scaled"] = max(
                    gaps["tangent_gap_scaled"],
                    abs(fine_engine["tangent_N_m"] - coarse_engine["tangent_N_m"])
                    / source_scales["tangent_N_m"])
                gaps["energy_gap_scaled"] = max(
                    gaps["energy_gap_scaled"],
                    abs(fine_engine["stored_energy_J"]
                        - coarse_engine["stored_energy_J"]) / source_scales["energy_J"],
                    abs(fine_engine["cumulative_dissipation_J"]
                        - coarse_engine["cumulative_dissipation_J"])
                    / source_scales["energy_J"])
                trapezoid_gap = max(trapezoid_gap, abs(
                    fine_engine["trapezoid_work_J"]
                    - coarse_engine["trapezoid_work_J"]))
                for fine_element, coarse_element in zip(
                        fine_engine["elements"], coarse_engine["elements"]):
                    gaps["state_gap_scaled"] = max(
                        gaps["state_gap_scaled"],
                        abs(fine_element["strain"] - coarse_element["strain"])
                        / source_scales["strain"],
                        abs(fine_element["eps_p"] - coarse_element["eps_p"])
                        / source_scales["strain"],
                        abs(fine_element["alpha"] - coarse_element["alpha"])
                        / source_scales["strain"])
                    gaps["stress_gap_scaled"] = max(
                        gaps["stress_gap_scaled"],
                        abs(fine_element["stress_Pa"]
                            - coarse_element["stress_Pa"]) / source_scales["stress_Pa"],
                        abs(fine_element["yield_Pa"]
                            - coarse_element["yield_Pa"]) / source_scales["stress_Pa"])
                    gaps["tangent_gap_scaled"] = max(
                        gaps["tangent_gap_scaled"],
                        abs(fine_element["tangent_Pa"]
                            - coarse_element["tangent_Pa"])
                        / source_scales["element_tangent_Pa"])
                    gaps["energy_gap_scaled"] = max(
                        gaps["energy_gap_scaled"],
                        abs(fine_element["stored_energy_J"]
                            - coarse_element["stored_energy_J"])
                        / source_scales["energy_J"],
                        abs(fine_element["cumulative_dissipation_J"]
                            - coarse_element["cumulative_dissipation_J"])
                        / source_scales["energy_J"])
                    if fine_element["regime"] != coarse_element["regime"]:
                        subdivision_mismatch += 1
            for field, expected in gaps.items():
                close(invariant[field], expected, f"{name} : invariance {field}")
                claim(expected <= CHAIN_THRESHOLDS["subdivision_" + field],
                      f"{name} : invariance {field} sous le seuil")
            close(invariant["trapezoid_work_gap_J"], trapezoid_gap,
                  f"{name} : écart trapèze subdivisé")
            claim(invariant["regime_mismatch_count"] == 0
                  and subdivision_mismatch == 0,
                  f"{name} : régimes aux sommets subdivisés")
        elif "subdivision_invariance" in case or "vertex_steps" in case:
            claim(False, f"{name} : invariance sans subdivision")

    # Raffinements et leurs résumés.
    refinements = raw["refinements"]
    summaries = raw["refinement_summary"]
    specs = [(base, parts) for base in CHAIN_REFINEMENT_BASES
             for parts in CHAIN_REFINEMENT_PARTS]
    expected_names = [f"raffinement_{base}_{parts}" for base, parts in specs]
    claim(isinstance(refinements, list) and len(refinements) == len(specs)
          and [item.get("name") for item in refinements] == expected_names,
          "les seize raffinements de la barre sont présents dans l'ordre")
    claim(isinstance(summaries, list) and len(summaries) == len(specs)
          and [item.get("name") for item in summaries] == expected_names,
          "les seize résumés de raffinement sont présents")
    refinement_metrics = {metric: 0.0 for metric in CHAIN_ERROR_KEYS}
    refinement_residual = 0.0
    refinement_iterations = 0
    refinement_mismatch = 0
    yield_element_tangent_max = 0.0
    yield_extra_count_max = 0
    yield_stiffness_max = 0.0
    gauge_keys = set(CHAIN_ERROR_KEYS) | {
        "iterations_max", "max_newton_residual_scaled", "regime_mismatch_count"}
    for refinement, summary_entry, (base, parts) in zip(
            refinements, summaries, specs):
        base_case = by_name[base]
        name = refinement["name"]
        where = "raffinement " + name
        for field in ("name", "description", "base_case",
                      "parts_per_segment", "element_count", "node_count",
                      "scales", "expect_trapezoid_exact", "steps", "metrics",
                      "gate_metrics", "newton", "step_count"):
            claim(field in refinement, where + " : champ " + field)
        claim(refinement["description"] and refinement["base_case"] == base
              and refinement["parts_per_segment"] == parts
              and refinement["element_count"] == 2 * parts
              and refinement["node_count"] == 2 * parts + 1,
              where + " : géométrie raffinée")
        claim(refinement["expect_trapezoid_exact"] is True
              and refinement["scales"] == base_case["scales"],
              where + " : attentes et échelles")
        ref_steps = refinement["steps"]
        claim(isinstance(ref_steps, list)
              and len(ref_steps) == refinement["step_count"]
              == len(base_case["steps"]),
              where + " : nombre de pas")
        max_errors = {metric: 0.0 for metric in CHAIN_ERROR_KEYS}
        gate_errors = {metric: 0.0 for metric in CHAIN_ERROR_KEYS}
        step_iterations = []
        step_residual = 0.0
        step_mismatch = 0
        gate_mismatch = 0
        for step_index, (step, base_step) in enumerate(
                zip(ref_steps, base_case["steps"])):
            tag = where + f"/pas {step_index + 1}"
            for field in ("step", "iterations", "residual_error_scaled",
                          "errors_scaled", "yield_boundary_step",
                          "plastic_indices", "tangents_Pa",
                          "series_tangent_N_m",
                          "yield_boundary_eligible_element_count",
                          "extra_plastic_element_count",
                          "missing_plastic_element_count",
                          "extra_plastic_alpha_error_scaled",
                          "regime_mismatch_count",
                          "expected_plastic_element_count",
                          "plastic_element_count",
                          "interface_displacement_m",
                          "expected_interface_displacement_m"):
                claim(field in step, tag + " : champ " + field)
            claim(step["step"] == step_index + 1, tag + " : numéro")
            claim(isinstance(step["errors_scaled"], dict)
                  and set(step["errors_scaled"]) == set(CHAIN_ERROR_KEYS),
                  tag + " : écarts complets")
            for metric in CHAIN_ERROR_KEYS:
                value = num(step["errors_scaled"][metric], tag + " " + metric)
                claim(0 <= value <= CHAIN_THRESHOLDS[metric],
                      tag + " : " + metric + " sous le seuil")
                max_errors[metric] = max(max_errors[metric], value)
            close(step["residual_error_scaled"],
                  step["errors_scaled"]["newton_residual_error_scaled"],
                  tag + " : résidu")
            claim(step["yield_boundary_step"] is base_step["reference"]["yield_boundary"],
                  tag + " : marque de seuil")
            base_ref = base_step["reference"]
            expected_tangents = [record["tangent_Pa"]
                                 for record in base_ref["elements"]
                                 for _ in range(parts)]
            claim(isinstance(step["tangents_Pa"], list)
                  and len(step["tangents_Pa"]) == 2 * parts,
                  tag + " : tangentes par sous-élément")
            for got, expected in zip(step["tangents_Pa"], expected_tangents):
                close(got, expected, tag + " tangente", rel=1e-7, abs_tol=1e-5)
            compliance = 0.0
            for sub_index, tangent in enumerate(step["tangents_Pa"]):
                parent = 0 if sub_index < parts else 1
                meta = base_case["elements"][parent]
                compliance += (meta["length_m"] / parts) / (
                    meta["area_m2"] * tangent)
            expected_series = 0.0 if any(
                tangent == 0 for tangent in step["tangents_Pa"]) else 1.0 / compliance
            close(step["series_tangent_N_m"], expected_series,
                  tag + " raideur série", rel=1e-7, abs_tol=1e-5)
            expected_plastic = [index for index, record in enumerate(
                [item for item in base_ref["elements"]
                 for _ in range(parts)]) if record["regime"] == "plastic"]
            claim(isinstance(step["plastic_indices"], list)
                  and step["plastic_indices"] == expected_plastic
                  and step["plastic_element_count"] == len(expected_plastic)
                  and step["expected_plastic_element_count"] == len(expected_plastic)
                  and step["extra_plastic_element_count"] == 0
                  and step["missing_plastic_element_count"] == 0
                  and step["extra_plastic_alpha_error_scaled"] <= CHAIN_THRESHOLDS[
                      "element_alpha_error_scaled"],
                  tag + " : éléments plastiques")
            claim(step["regime_mismatch_count"] == 0, tag + " : régimes")
            step_iterations.append(step["iterations"])
            step_residual = max(step_residual,
                                step["errors_scaled"]["newton_residual_error_scaled"])
            step_mismatch += step["regime_mismatch_count"]
            gated = dict(step["errors_scaled"])
            if step["yield_boundary_step"] and step["regime_mismatch_count"]:
                for field in ("tangent_stiffness_error_scaled",
                              "element_tangent_error_scaled"):
                    gated[field] = 0.0
            for metric in CHAIN_ERROR_KEYS:
                gate_errors[metric] = max(gate_errors[metric], gated[metric])
            gate_count = 0 if step["yield_boundary_step"] else step["regime_mismatch_count"]
            gate_mismatch += gate_count
            eligible = 0
            if step["yield_boundary_step"]:
                eligible = parts * sum(
                    1 for record in base_ref["elements"]
                    if record["regime"] == "elastic"
                    and abs(abs(record["stress_Pa"]) - record["yield_Pa"])
                    <= 1e-9 * max(abs(record["yield_Pa"]), 1.0))
            claim(step["yield_boundary_eligible_element_count"] == eligible,
                  tag + " : éléments éligibles au seuil")
            interface = base_ref["nodes"][1]["u_m"]
            claim(step["expected_interface_displacement_m"] == interface,
                  tag + " déplacement attendu")
            gap = abs(step["interface_displacement_m"] - interface) / base_case["scales"]["displacement_m"]
            claim(gap <= CHAIN_THRESHOLDS["interface_displacement_error_scaled"],
                  tag + " déplacement interface")
            if step["yield_boundary_step"]:
                errors = step["errors_scaled"]
                yield_element_tangent_max = max(
                    yield_element_tangent_max,
                    errors["element_tangent_error_scaled"])
                yield_stiffness_max = max(
                    yield_stiffness_max,
                    errors["tangent_stiffness_error_scaled"])
                yield_extra_count_max = max(
                    yield_extra_count_max, step["extra_plastic_element_count"])
        expected_metrics = dict(max_errors)
        expected_metrics["iterations_max"] = max(step_iterations)
        expected_metrics["max_newton_residual_scaled"] = step_residual
        expected_metrics["regime_mismatch_count"] = step_mismatch
        expected_gate = dict(gate_errors)
        expected_gate["iterations_max"] = max(step_iterations)
        expected_gate["max_newton_residual_scaled"] = step_residual
        expected_gate["regime_mismatch_count"] = gate_mismatch
        claim(set(refinement["metrics"]) == gauge_keys
              and set(refinement["gate_metrics"]) == gauge_keys,
              where + " : clés de métriques")
        for field, expected in expected_metrics.items():
            close(refinement["metrics"][field], expected, where + " métrique " + field)
        for field, expected in expected_gate.items():
            close(refinement["gate_metrics"][field], expected,
                  where + " métrique filtrée " + field)
        newton = refinement["newton"]
        claim(isinstance(newton, dict)
              and set(newton) == {"iterations_per_step", "max_iterations",
              "max_residual_scaled", "all_converged"}
              and newton["iterations_per_step"] == step_iterations
              and newton["max_iterations"] == max(step_iterations)
              and newton["all_converged"] is True,
              where + " : Newton")
        close(newton["max_residual_scaled"], step_residual, where + " résidu max")
        claim(isinstance(summary_entry, dict)
              and summary_entry.get("base_case") == base
              and summary_entry.get("parts_per_segment") == parts
              and summary_entry.get("element_count") == 2 * parts
              and summary_entry.get("node_count") == 2 * parts + 1
              and summary_entry.get("step_count") == len(ref_steps)
              and summary_entry.get("iterations_max") == max(step_iterations)
              and summary_entry.get("regime_mismatch_count") == step_mismatch
              and summary_entry.get("gate_regime_mismatch_count") == gate_mismatch,
              where + " : résumé cohérent")
        close(summary_entry["max_newton_residual_scaled"], step_residual,
              where + " résumé résidu")
        for field in ("max_errors_scaled", "max_gated_errors_scaled"):
            claim(isinstance(summary_entry[field], dict)
                  and set(summary_entry[field]) == set(CHAIN_ERROR_KEYS),
                  where + " : " + field)
        for metric in CHAIN_ERROR_KEYS:
            close(summary_entry["max_errors_scaled"][metric], max_errors[metric],
                  where + " résumé " + metric)
            close(summary_entry["max_gated_errors_scaled"][metric],
                  gate_errors[metric], where + " résumé filtré " + metric)
            refinement_metrics[metric] = max(
                refinement_metrics[metric], max_errors[metric])
        refinement_residual = max(refinement_residual, step_residual)
        refinement_iterations = max(refinement_iterations, max(step_iterations))
        refinement_mismatch += step_mismatch

    # Résumé global recalculé.
    summary = raw["summary"]
    expected_summary_keys = {
        "case_count", "step_count", "refinement_case_count",
        "refinement_element_counts", "refinement_max_elements",
        "refinement_max_parts", "refinement_step_count",
        "subdivision_case_count", "issues_count", "issue_cases",
        "regime_mismatch_count", "newton_all_converged", "iterations_max",
        "work_quadrature", "cycle_reference_final",
        "cycle_deux_sections_final",
        "yield_boundary_element_tangent_error_scaled_max",
        "yield_boundary_extra_plastic_count_max",
        "yield_boundary_tangent_stiffness_error_scaled_max",
    }
    expected_summary_keys |= {"max_" + metric for metric in CHAIN_ERROR_KEYS}
    expected_summary_keys |= {"max_newton_residual_scaled"}
    expected_summary_keys |= {"max_refinement_" + metric
                              for metric in CHAIN_ERROR_KEYS}
    claim(isinstance(summary, dict)
          and set(summary) == expected_summary_keys,
          "le résumé global de la barre est complet")
    claim(summary["case_count"] == len(cases)
          and summary["step_count"] == sum(len(case["steps"]) for case in cases)
          and summary["refinement_case_count"] == len(refinements)
          and summary["refinement_step_count"] == sum(
              len(item["steps"]) for item in refinements)
          and summary["subdivision_case_count"] == sum(
              1 for case in cases if "subdivision_of" in case),
          "les compteurs du résumé globale concordent")
    claim(summary["refinement_element_counts"] == sorted(
        {item["element_count"] for item in refinements})
          and summary["refinement_max_elements"] == max(
              item["element_count"] for item in refinements)
          and summary["refinement_max_parts"] == max(
              item["parts_per_segment"] for item in refinements),
          "les niveaux de raffinement du résumé concordent")
    claim(summary["issues_count"] == 0 and summary["issue_cases"] == []
          and summary["regime_mismatch_count"] == 0
          and summary["newton_all_converged"] is True,
          "aucune alerte ni désaccord de régime")
    claim(summary["iterations_max"] == max(
        [max(case["newton"]["max_iterations"] for case in cases)]
        + [max(item["newton"]["max_iterations"] for item in refinements)]),
        "itérations maximales du résumé")
    for metric in CHAIN_ERROR_KEYS:
        expected = max(case["metrics"][metric] for case in cases)
        close(summary["max_" + metric], expected, "résumé max_" + metric)
        expected_ref = max(item["metrics"][metric] for item in refinements)
        close(summary["max_refinement_" + metric], expected_ref,
              "résumé max_refinement_" + metric)
    close(summary["max_newton_residual_scaled"],
          max(case["metrics"]["max_newton_residual_scaled"] for case in cases),
          "résumé résidu Newton")
    close(summary["yield_boundary_element_tangent_error_scaled_max"],
          yield_element_tangent_max, "résumé seuil tangente élément")
    claim(summary["yield_boundary_extra_plastic_count_max"]
          == yield_extra_count_max, "résumé seuil plastique supplémentaire")
    close(summary["yield_boundary_tangent_stiffness_error_scaled_max"],
          yield_stiffness_max, "résumé seuil raideur")
    aligned = [case["name"] for case in cases if case["expect_trapezoid_exact"]]
    crossing = [case["name"] for case in cases
                if case["require_trapezoid_mismatch"]]
    quadrature = summary["work_quadrature"]
    claim(isinstance(quadrature, dict)
          and set(quadrature) == {"aligned_cases", "max_trapezoid_increment_gap_by_case",
                                  "threshold_crossing_cases"}
          and quadrature["aligned_cases"] == aligned
          and quadrature["threshold_crossing_cases"] == crossing,
          "quadrature du travail dans le résumé")
    claim(quadrature["max_trapezoid_increment_gap_by_case"] == max_by_case,
          "écarts maximaux du trapèze par cas")
    for case_name in ("cycle_reference", "cycle_deux_sections"):
        case = by_name[case_name]
        final_engine = case["steps"][-1]["engine"]
        final_ref = case["steps"][-1]["reference"]
        summary_final = summary[case_name + "_final"]
        claim(isinstance(summary_final, dict)
              and set(summary_final) == {"engine", "reference"},
              "résumé final " + case_name)
        expected_engine = {
            "cumulative_dissipation_J": final_engine["cumulative_dissipation_J"],
            "displacement_m": final_engine["displacement_m"],
            "force_N": final_engine["force_N"],
            "stored_energy_J": final_engine["stored_energy_J"],
            "trapezoid_work_J": final_engine["trapezoid_work_J"],
        }
        expected_ref = {
            "cumulative_dissipation_J": final_ref["cumulative_dissipation_J"],
            "exact_segmented_work_J": final_ref["exact_segmented_work_J"],
            "force_N": final_ref["force_N"],
            "stored_energy_J": final_ref["stored_energy_J"],
        }
        claim(set(summary_final["engine"]) == set(expected_engine)
              and set(summary_final["reference"]) == set(expected_ref),
              "résumé final complet " + case_name)
        for field, expected in expected_engine.items():
            close(summary_final["engine"][field], expected,
                  f"résumé final moteur {case_name} {field}")
        for field, expected in expected_ref.items():
            close(summary_final["reference"][field], expected,
                  f"résumé final référence {case_name} {field}")

    # Résumés par cas.
    case_summaries = raw["case_summary"]
    claim(isinstance(case_summaries, list)
          and len(case_summaries) == len(cases)
          and [item.get("name") for item in case_summaries]
          == [case["name"] for case in cases],
          "les résumés des sept cas sont présents")
    for case, item in zip(cases, case_summaries):
        name = case["name"]
        final = case["steps"][-1]
        expected = {
            "step_count": len(case["steps"]),
            "element_count": len(case["elements"]),
            "node_count": len(case["elements"]) + 1,
            "iterations_max": case["newton"]["max_iterations"],
            "max_newton_residual_scaled": case["newton"]["max_residual_scaled"],
            "regime_mismatch_count": case["metrics"]["regime_mismatch_count"],
            "expect_trapezoid_exact": case["expect_trapezoid_exact"],
            "trapezoid_exact_all_steps": all(
                step["reference"]["trapezoid_exact_at_step"]
                for step in case["steps"]),
            "max_abs_trapezoid_increment_gap_J":
                case["max_abs_trapezoid_increment_gap_J"],
            "description": case["description"],
        }
        for field, value in expected.items():
            if isinstance(value, (bool, str)):
                claim(item[field] == value, f"{name} : résumé {field}")
            else:
                close(item[field], value, f"{name} : résumé {field}")
        expected_final = {
            "displacement_m": final["engine"]["displacement_m"],
            "force_N": final["engine"]["force_N"],
            "reaction_left_N": final["engine"]["reaction_left_N"],
            "stored_energy_J": final["engine"]["stored_energy_J"],
            "cumulative_dissipation_J":
                final["engine"]["cumulative_dissipation_J"],
            "exact_segmented_work_J":
                final["reference"]["exact_segmented_work_J"],
            "trapezoid_work_J": final["engine"]["trapezoid_work_J"],
            "interface_displacement_m": final["engine"]["nodes"][1]["u_m"],
        }
        claim(set(item["final"]) == set(expected_final), f"{name} : final complet")
        for field, value in expected_final.items():
            close(item["final"][field], value, f"{name} : final {field}")
        claim(isinstance(item["max_errors_scaled"], dict)
              and set(item["max_errors_scaled"]) == set(CHAIN_ERROR_KEYS),
              f"{name} : max_errors_scaled complet")
        for metric in CHAIN_ERROR_KEYS:
            close(item["max_errors_scaled"][metric], case["metrics"][metric],
                  f"{name} : max_errors_scaled {metric}")

    # Textes et tableaux de la section.
    key = "chain"
    cycle = by_name["cycle_reference"]
    hetero = by_name["cycle_deux_sections"]
    coarse = by_name["cycle_reference_grossier"]
    claim(abs(cases[1]["steps"][2]["reference"]["trapezoid_increment_gap_J"])
          == cases[1]["max_abs_trapezoid_increment_gap_J"], "écart maximal à l’inversion")
    chart = chain_chart("fig-barre", (("cycle_reference", cycle["steps"]),
                                      ("cycle_deux_sections", hetero["steps"])))

    def case_rows(case, index):
        rows = []
        for step_index, step in enumerate(case["steps"]):
            path = f"cases/{index}/steps/{step_index}"
            rows.append([
                d.n(key, path + "/step", "int"),
                d.n(key, path + "/engine/displacement_m", "f2", "mm"),
                d.n(key, path + "/engine/nodes/1/u_m", "f2", "mm"),
                d.n(key, path + "/engine/force_N", "f2", "kilo"),
                d.n(key, path + "/engine/stored_energy_J", "f1"),
                d.n(key, path + "/engine/cumulative_dissipation_J", "f1"),
                d.n(key, path + "/engine/trapezoid_work_J", "f1"),
            ])
        return rows

    coarse_rows = []
    for step_index in range(len(coarse["steps"])):
        path = f"cases/1/steps/{step_index}"
        coarse_rows.append([
            d.n(key, path + "/step", "int"),
            d.n(key, path + "/engine/displacement_m", "f2", "mm"),
            d.n(key, path + "/engine/force_N", "f1", "kilo"),
            d.n(key, path + "/engine/trapezoid_work_J", "f1"),
            d.n(key, path + "/reference/exact_segmented_work_J", "f1"),
            d.n(key, path + "/work_balance/engine_stored_plus_dissipated_J", "f1"),
            d.n(key, path + "/work_balance/trapezoid_increment_gap_J", "f1"),
        ])
    refinement_rows = []
    for index, entry in enumerate(summaries):
        path = f"refinement_summary/{index}"
        base_label = ("cycle de référence" if entry["base_case"] == "cycle_reference"
                      else "deux sections")
        refinement_rows.append([
            base_label,
            d.n(key, path + "/element_count", "int"),
            d.n(key, path + "/max_errors_scaled/displacement_error_scaled", "s2"),
            d.n(key, path + "/max_errors_scaled/force_error_scaled", "s2"),
            d.n(key, path + "/max_errors_scaled/stored_energy_error_scaled", "s2"),
            d.n(key, path + "/max_errors_scaled/cumulative_dissipation_error_scaled",
                "s2"),
            d.n(key, path + "/max_newton_residual_scaled", "s2"),
            d.n(key, path + "/regime_mismatch_count", "int"),
        ])
    rows = [
        case_rows(cycle, 0),
        case_rows(hetero, 2),
    ]
    return f"""
<section id="barre-plastique"><h2>Barre élastoplastique globale et API PlasticChain</h2>
<p>Le point matériel précédent est ici assemblé en une barre unidimensionnelle
de plusieurs éléments en série, encastrée à gauche et pilotée par le déplacement de
son extrémité droite. Les nœuds intérieurs sont libres et résolus par Newton
global avec matrice tridiagonale ; la loi élastoplastique reste celle du binaire
<code>plastic</code>. Le client Python <code>catory.PlasticChain</code> décrit les
éléments par <code>ChainElement</code> ou des triplets longueur, section et
matériau <code>PlasticMaterial</code>. Sa méthode <code>to_text</code> écrit le
modèle texte documenté et <code>history(displacements)</code> exécute
<code>plastic chain</code> ; aucun moteur de repli ne calcule en Python. Les
historiques <code>ChainHistory</code>, pas <code>ChainStep</code>, nœuds
<code>ChainNodeState</code> et états d'élément <code>ChainElementState</code>
sont gelés et immuables. Les erreurs <code>InputRejected</code>,
<code>SolveFailed</code> et <code>OutputError</code> distinguent un modèle refusé,
un échec de résolution et une sortie incohérente. Le détail du format et des
limites figure dans <code>plastic/CHAIN.md</code>, <code>python/README.md</code>
et <code>plastic/chain_validation/README.md</code>.</p>
<pre>import catory

bar = catory.PlasticChain([
    (1.0, 1e-4, catory.PlasticMaterial(200e9, 200e6, 20e9)),
    (1.0, 1e-4, catory.PlasticMaterial(200e9, 400e6, 20e9)),
])
history = bar.history([0.0, 0.002, 0.0044, 0.002, -0.0004, -0.0028, 0.0])
print(history[-1].force_n, history[-1].nodes[1].displacement_m)
PYTHONPATH=python python3 python/examples/plastic_bar.py</pre>
<p>L'étude validée contient {d.n(key, "summary/case_count")} cas,
{d.n(key, "summary/step_count")} pas et {d.n(key, "summary/refinement_case_count")} raffinements.
Les références fermées sont calculées en arithmétique rationnelle exacte :
retour élastoplastique uniaxial, équilibre de série par combinaisons de régimes et
travail intégré par segments linéaires aux seuils. Le cycle de référence à
sept pas alterne traction, décharge et compression jusqu'au retour à déplacement nul ;
le cas hétérogène à huit pas combine deux longueurs, sections et matériaux
distincts. Les deux trajets passent en compression. Le trajet hétérogène
se termine à un déplacement imposé de {d.n(key, "cases/2/steps/7/engine/displacement_m", "f1", "mm")} mm.</p>
{chart}
{table("Cycle de référence à sept pas : déplacement, effort et énergies",
       ["pas", "D (mm)", "u intérieur (mm)", "N (kN)", "stockée (J)",
        "dissipation cumulée (J)", "travail trapèze (J)"],
       rows[0], d.ref(key))}
<p>Au retour final du cycle de référence, l'effort s'annule, l'énergie stockée
vaut {d.n(key, "summary/cycle_reference_final/engine/stored_energy_J", "f0")}&nbsp;J,
la dissipation cumulée {d.n(key, "summary/cycle_reference_final/engine/cumulative_dissipation_J", "f0")}&nbsp;J
et le travail {d.n(key, "summary/cycle_reference_final/reference/exact_segmented_work_J", "f0")}&nbsp;J.
La gauche plastifie au troisième pas, la droite reste élastique ; la compression
recharge la gauche jusqu'au seuil inverse.</p>
{table("Cycle hétérogène à huit pas : déplacement, effort et énergies",
       ["pas", "D (mm)", "u intérieur (mm)", "N (kN)", "stockée (J)",
        "dissipation cumulée (J)", "travail trapèze (J)"],
       rows[1], d.ref(key))}
<p>Sur le cycle hétérogène, les deux éléments plastifient successivement puis en
compression ; au sommet final, l'effort vaut
{d.n(key, "summary/cycle_deux_sections_final/engine/force_N", "f0")}&nbsp;N,
l'énergie stockée {d.n(key, "summary/cycle_deux_sections_final/engine/stored_energy_J", "f1")}&nbsp;J,
la dissipation cumulée {d.n(key, "summary/cycle_deux_sections_final/engine/cumulative_dissipation_J", "f0")}&nbsp;J
et le travail segmenté exact {d.n(key, "summary/cycle_deux_sections_final/reference/exact_segmented_work_J", "f1")}&nbsp;J,
égal au trapèze direct à l'arrondi près. La permutation des deux éléments
conserve effort et travail et échange le déplacement intérieur.</p>
<h3>Travail trapézoïdal direct contre segments aux seuils</h3>
<p>Le trapèze direct entre les deux extrémités d'un pas n'est exact que si le
pas reste sur une branche affine effort-déplacement. Le trajet réduit aux
extrema du cycle saute deux seuils de pente : son travail trapézoïdal final vaut
{d.n(key, "cases/1/steps/3/engine/trapezoid_work_J", "f0")}&nbsp;J contre
{d.n(key, "cases/1/steps/3/reference/exact_segmented_work_J", "f0")}&nbsp;J
pour le travail segmenté et pour énergie stockée plus dissipation. L'écart
incrémental maximal atteint {d.n(key, "cases/1/max_abs_trapezoid_increment_gap_J", "f0")}&nbsp;J
au pas {d.n(key, "cases/1/steps/2/step")}, pendant l’inversion.</p>
{table("Trajet grossier : travail trapézoïdal direct et travail segmenté",
       ["pas", "D (mm)", "N (kN)", "trapèze cumulé (J)", "segmenté cumulé (J)",
        "stockée + dissipation (J)", "écart incrémental (J)"],
       coarse_rows, d.ref(key))}
<p>La subdivision du trajet conserve les états aux sommets mais le trapèze
direct reste sensible au découpage : son écart maximal entre sommets subdivisés
et cycle suivant vaut {d.n(key, "cases/6/subdivision_invariance/trapezoid_work_gap_J", "f1")}&nbsp;J.
Les deux cycles complets, dont les seuils sont des sommets, gardent un trapèze
direct exact à chaque pas.</p>
<h3>Équilibre global et raffinement spatial</h3>
<p>À chaque pas, la réaction gauche équilibre l’effort calculé à droite, les deux éléments
portent le même effort et le résidu libre converge sous le seuil Newton. Les
écarts normalisés maximaux valent
{d.n(key, "summary/max_equilibrium_reaction_error_scaled", "s2")} pour la réaction,
{d.n(key, "summary/max_equilibrium_element_error_scaled", "s2")} pour l'équilibre
des éléments et {d.n(key, "summary/max_newton_residual_scaled", "s2")} pour le
résidu Newton, pour un seuil de
{d.n(key, "thresholds/newton_residual_error_scaled", "s1")} ; les
{d.n(key, "summary/step_count")} pas convergent en au plus
{d.n(key, "summary/iterations_max")} itérations.</p>
<p>Le raffinement divise chaque segment des deux cycles jusqu'à
{d.n(key, "summary/refinement_max_parts")} parties, soit de
{d.n(key, "summary/refinement_element_counts/0")} à
{d.n(key, "summary/refinement_element_counts/7")} éléments et
{d.n(key, "summary/refinement_step_count")} pas raffinés. Les écarts normalisés
maximaux restent sous les seuils de
{d.n(key, "thresholds/force_error_scaled", "s1")} : ils atteignent
{d.n(key, "summary/max_refinement_node_displacement_error_scaled", "s2")} en
déplacement nodal, {d.n(key, "summary/max_refinement_force_error_scaled", "s2")} en
effort, {d.n(key, "summary/max_refinement_stored_energy_error_scaled", "s2")} en
énergie stockée et
{d.n(key, "summary/max_refinement_cumulative_dissipation_error_scaled", "s2")} en
dissipation cumulée, avec un résidu Newton maximal de
{d.n(key, "summary/max_refinement_newton_residual_error_scaled", "s2")}.</p>
{table("Raffinement spatial : erreurs normalisées maximales sur les pas",
       ["cas de base", "éléments", "déplacement", "effort", "énergie stockée",
        "dissipation cumulée", "résidu Newton", "désaccords de régime"],
       refinement_rows, d.ref(key))}
<p>Cette invariance reproduit la solution exacte affine par section sur chaque
sous-élément ; elle ne mesure pas un ordre de convergence spatial et aucune
extrapolation n'est faite au-delà de
{d.n(key, "summary/refinement_max_elements")} éléments. Tous les régimes
concordent, sans désaccord de régime.</p>
<h3>Convention numérique au seuil de plasticité</h3>
<p>Lorsqu'un essai plastique dépasse le seuil courant dans la bande d'arrondi
<code>16 ε min(max_i |u_i| / L_e, n Y_courant / E_e)</code>, où ε est la machine
<code>binary64</code>, le moteur réévalue l'état sur la branche élastique à la limite. Le
premier terme borne la perte de précision des différences de déplacement
nodales ; le second plafonne l'arrondi accumulé sur n éléments à la déformation
élastique limite. C'est une convention numérique : un dépassement dans cette
bande reste indiscernable de l'arrondi et n'est pas revendiqué comme une
prédiction physique. Après cette convention, sur tous les pas raffinés au seuil,
les écarts normalisés maximaux de tangente d'élément valent
{d.n(key, "summary/yield_boundary_element_tangent_error_scaled_max", "s2")}, de
raideur série {d.n(key, "summary/yield_boundary_tangent_stiffness_error_scaled_max", "s2")},
et aucun élément plastique supplémentaire n'est compté
({d.n(key, "summary/yield_boundary_extra_plastic_count_max")}).</p>
<p><strong>Limites.</strong> Barre unidimensionnelle en petites déformations,
écrouissage isotrope linéaire avec H strictement positif pour la référence
fermée, chargement par déplacement imposé au seul nœud droit, sans effort
intérieur, charge répartie ni autre condition aux limites. Aucun adoucissement,
écrouissage cinématique, viscosité, endommagement ni dilatation thermique.
La référence Python et l'API sont couvertes par les tests du dépôt, sans second
moteur ; Cast3M, machine virtuelle et lancement différé ne sont pas utilisés.
Blood : {d.s(key, "provenance/blood_version")} ; Python :
{d.s(key, "provenance/python_version")}. Reproduction depuis la racine du dépôt :</p>
<pre>make -C plastic plastic
python3 -I plastic/chain_validation/measure.py --json plastic/chain_validation/results.new.json
python3 -m unittest discover -s plastic/chain_validation -v</pre>
<p>La mesure écrit dans un fichier distinct (<code>plastic/chain_validation/results.new.json</code>) sans
écraser la référence ; la suite <code>unittest</code> relit et recontrôle le fichier de référence
<code>plastic/chain_validation/results.json</code> (dont la commande historique attestée reste conservée
dans le rapport), pas le fichier <code>.new.json</code>.</p>
</section>"""


def dynamics(d):
    key = "dynamic"
    report = d.data(key)
    model_data = report.get("model")
    claim(model_data == dict(length_m=2., area_m2=1e-4, young_Pa=200e9,
                             density_kg_m3=8000., amplitude_m=1e-4), "barre modale de référence")
    period = 4 * model_data["length_m"] * math.sqrt(model_data["density_kg_m3"] / model_data["young_Pa"])
    omega = 2 * math.pi / period

    def close(value, expected, label):
        claim(type(value) in (float, int) and math.isclose(value, expected, rel_tol=1e-10),
              "mode longitudinal, " + label)

    close(report.get("period_s"), period, "période continue")
    close(report.get("omega_rad_s"), omega, "pulsation continue")
    fingerprints = report.get("sources")
    claim(isinstance(fingerprints, dict) and set(fingerprints) == {
        "workspace.blood", "src/input.blood", "src/main.blood", "src/package.blood",
        "src/solver.blood", "validation/mode.py", "validation/measure.py"},
        "liste des sources dynamiques")
    for digest in [report.get("binary_sha256"), *fingerprints.values()]:
        claim(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)
              and digest != "0" * 64, "empreinte dynamique")
    tables = []
    for series, title in (("space", "Dispersion spatiale à pas de temps constant"),
                          ("time", "Retard de phase à maillage constant")):
        data = report.get(series)
        claim(isinstance(data, list) and len(data) == 5, title)
        rows = []
        previous = None
        for i, row in enumerate(data):
            n, samples = (4 * 2**i, 64) if series == "space" else (16, 16 * 2**i)
            claim(row.get("elements") == n and row.get("steps_per_period") == samples, title)
            dt = period / samples
            theta = math.pi / (2 * n)
            exact_h = omega * 2 * math.sin(theta / 2) / theta * math.sqrt(3 / (2 + math.cos(theta)))
            close(row.get("dt_s"), dt, "pas de temps")
            close(row.get("initial_omega_rad_s"), exact_h, "pulsation semi-discrète")
            close(row.get("phase_rate_rad_s"), 2 * math.atan(exact_h * dt / 2) / dt, "phase")
            close(row.get("space_error"), row["initial_omega_rad_s"] / omega - 1, "écart spatial")
            close(row.get("time_error"), 1 - row["phase_rate_rad_s"] / row["initial_omega_rad_s"],
                  "écart temporel")
            for name in ("max_residual_N", "max_energy_error", "max_tip_error"):
                limit = 1e-6 if name == "max_residual_N" else 1e-10
                claim(type(row.get(name)) in (float, int) and 0 <= row[name] <= limit, name)
            error = row[series + "_error"]
            claim(error > 0, "signe de la dispersion")
            if previous is not None:
                close(row.get("order"), math.log2(previous / error), "ordre de convergence")
                claim(abs(row["order"] - 2) <= .05, "convergence du second ordre")
            previous = error
            path = f"{series}/{i}/"
            rows.append([d.n(key, path + "elements"), d.n(key, path + "steps_per_period"),
                         d.n(key, path + series + "_error", "s4"),
                         d.n(key, path + "order", "f5") if i else "—",
                         d.n(key, path + "max_residual_N", "s3"),
                         d.n(key, path + "max_energy_error", "s3")])
        tables.append(table(title, ["éléments", "pas par période", "écart relatif", "ordre",
                                    "résidu max. (N)", "écart relatif d’énergie max."], rows, d.ref(key)))
    return f"""
<section id="dynamique"><h2>Vibration longitudinale d’une barre encastrée à gauche et libre à droite</h2>
<p>Le maillage augmente la pulsation du premier mode, tandis que le schéma temporel
la réduit. Une mesure unique de la période pourrait masquer ces deux erreurs.
Les essais les isolent sur une barre homogène de {d.n(key, "model/length_m")} m,
de section {d.n(key, "model/area_m2", "g")} m², de module
{d.n(key, "model/young_Pa", "g", "giga")} GPa et de masse volumique
{d.n(key, "model/density_kg_m3")} kg/m³. La barre part du repos avec un déplacement
sinusoïdal d’amplitude {d.n(key, "model/amplitude_m", "g", "mm")} mm.
Sans force extérieure ni amortissement, la période continue vaut
{d.n(key, "period_s", "g")} s.</p>
<div class="eq">u(x,0) = U sin(πx/(2L)) &nbsp;·&nbsp; T = 4L√(ρ/E) &nbsp;·&nbsp; ω = 2π/T</div>
<p>La masse cohérente des éléments linéaires donne une pulsation ωₕ que l’on mesure
avant le premier pas par <span class="eq">√(−a(L,0)/u(L,0))</span>. Le premier tableau donne <span class="eq">ωₕ/ω − 1</span>. Chaque ligne divise par deux la longueur des éléments.</p>
{tables[0]}
<p>À maillage fixé, on relève au quart de la période la phase du mouvement en bout de barre.
La phase divisée par t donne ωₙ, à comparer à la prédiction de Newmark à
accélération moyenne. Le second tableau donne le retard relatif <span class="eq">1 − ωₙ/ωₕ</span>.</p>
<div class="eq">φ = atan2(−v(L,t)/ωₕ, u(L,t)) &nbsp;·&nbsp; ωₙ = φ/t &nbsp;·&nbsp;
ω<sub>Newmark</sub> = 2 atan(ωₕ Δt/2)/Δt</div>
{tables[1]}
<p>Les deux séries convergent au second ordre. L’ordre est le logarithme en base
deux du rapport de deux écarts successifs. Le résidu porte sur les nœuds libres.
L’énergie cinétique et l’énergie de déformation sont additionnées et comparées à
l’énergie initiale théorique du mode discret. Cette vérification du premier mode
libre ne permet pas de conclure sur les modes supérieurs ou la réponse forcée.</p>
</section>"""


def contact_chart(ident, steps):
    """Déplacements des deux butées le long du cycle de charge."""
    series = [
        ("déplacement gauche (µm)", [step["u_m"][0] * 1e6 for step in steps]),
        ("déplacement droit (µm)", [step["u_m"][1] * 1e6 for step in steps]),
    ]
    loads = [step["load_each_N"] for step in steps]
    height, left, right, top, bottom = 340, 74, 620, 24, 270
    xs = loads
    ys = [y for _, values in series for y in values]
    xlo, xhi, ylo, yhi = min(xs), max(xs), min(ys), max(ys)
    xpad = 0.08 * (xhi - xlo) or 1.0
    ypad = 0.12 * (yhi - ylo) or 1.0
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
                f'charge par point F (N)</text>'
                f'<text transform="translate(14 {(top + bottom) / 2:.0f}) rotate(-90)" '
                f'text-anchor="middle">déplacement (µm)</text>')
    for index, (name, values) in enumerate(series, 1):
        line = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, values))
        body.append(f'<polyline class="line s{index}" points="{line}"/>')
        for step_index, (x, y) in enumerate(zip(xs, values), 1):
            cx, cy = px(x), py(y)
            if index == 1:
                mark = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" class="mark s1"'
                tag = "circle"
            else:
                mark = f'<rect x="{cx - 4:.1f}" y="{cy - 4:.1f}" width="8" height="8" class="mark s2"'
                tag = "rect"
            body.append(f'{mark} data-y="{y!r}"><title>{esc(name)}, pas {step_index} : '
                        f'{short(y)} µm à {short(x)} N</title></{tag}>')
    return figure(
        ident,
        "Réponse des deux butées au cycle de charge",
        "Déplacement des nœuds gauche et droit en micromètres en fonction de la charge "
        "égale appliquée à chaque nœud, dans l’ordre des pas du cycle avec montée, "
        "descente et inversion. Les butées se ferment aux deux seuils puis se rouvrent.",
        "".join(body), height, [name for name, _ in series], True)


def contact(d):
    try:
        return _contact(d)
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError) as exc:
        raise SystemExit("les résultats de contact ne soutiennent plus cette phrase : "
                         + repr(exc))


def _contact(d):
    key = "contact"
    raw = d.data(key)

    def num(value, where):
        claim(isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value), where + " : nombre fini attendu")
        return float(value)

    def fingerprint(value, where):
        claim(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None
              and value != "0" * 64, where + " : empreinte SHA-256 attendue")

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
            claim(math.isfinite(node), where + " : nombre fini attendu")
        else:
            claim(False, where + " : type JSON inattendu")

    def reference(load):
        if load <= 10 / 3:
            a, b = load / 5, 3 * load / 10
        elif load <= 10:
            a, b = (load + 10) / 20, 1.0
        else:
            a = b = 1.0
        left, right = 10 * a, 10 * (b - a)
        return a, b, load - left + right, load - right, -left, 5 * (a * a + (b - a) ** 2) * 1e-6

    claim(isinstance(raw, dict), "le rapport de contact est un objet JSON")
    for field in ("binary_sha256", "sources", "thresholds_N", "levels"):
        claim(field in raw, f"le rapport de contact contient le champ {field}")
    fingerprint(raw["binary_sha256"], "binaire contact")
    sources = raw["sources"]
    claim(isinstance(sources, dict), "les sources de contact forment un objet")
    required_sources = {
        "src/input.blood", "src/main.blood", "src/package.blood", "src/solver.blood",
        "tests/test_contact.py", "validation/measure.py", "workspace.blood",
    }
    claim(required_sources <= set(sources), "la provenance de contact est complète")
    for name, digest in sources.items():
        claim(isinstance(name, str) and name and not name.startswith("/")
              and ".." not in name.split("/"), "chemin relatif de source contact")
        fingerprint(digest, "source contact " + name)
    finite(sources, key + "/sources")

    thresholds = raw["thresholds_N"]
    claim(isinstance(thresholds, list) and len(thresholds) == 2,
          "deux seuils de contact sont enregistrés")
    low, high = num(thresholds[0], "seuil bas"), num(thresholds[1], "seuil haut")
    claim(math.isclose(low, 10 / 3, rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(high, 10.0, rel_tol=1e-12, abs_tol=1e-12),
          "les seuils de contact correspondent au banc à deux butées")

    levels = raw["levels"]
    claim(isinstance(levels, list) and len(levels) == 8,
          "les huit maillages de contact sont présents")
    expected_elements = [2, 4, 8, 16, 32, 64, 128, 256]
    expected_loads = [0.0, 2.0, 10 / 3, 6.0, 10.0, 15.0, 10.0, 6.0, 10 / 3, 2.0, 0.0, -5.0, 0.0]
    maxima_keys = {"displacement_m", "force_N", "energy_J", "work_J",
                   "equilibrium_N", "penetration_m", "complementarity_J"}
    maxima_limits = {"displacement_m": 1e-15, "force_N": 1e-9, "energy_J": 1e-15,
                     "work_J": 1e-15, "equilibrium_N": 1e-9,
                     "penetration_m": 1e-15, "complementarity_J": 1e-15}
    for level_index, (level, elements) in enumerate(zip(levels, expected_elements)):
        where = f"contact/levels/{level_index}"
        claim(isinstance(level, dict), where + " : objet attendu")
        for field in ("elements", "steps", "maxima"):
            claim(field in level, f"{where} : champ {field} présent")
        finite(level, where)
        claim(level["elements"] == elements, f"{where} : nombre d’éléments attendu")
        maxima = level["maxima"]
        claim(isinstance(maxima, dict) and set(maxima) == maxima_keys,
              f"{where} : erreurs maximales complètes")
        for name, limit in maxima_limits.items():
            value = num(maxima[name], f"{where}/maxima/{name}")
            claim(0 <= value <= limit, f"{where}/maxima/{name} : écart dans la tolérance")
        steps = level["steps"]
        claim(isinstance(steps, list) and len(steps) == len(expected_loads),
              f"{where} : les treize pas du cycle sont présents")
        previous_load = previous_sum = work = 0.0
        for step_index, (step, expected_load) in enumerate(zip(steps, expected_loads)):
            spot = f"{where}/steps/{step_index}"
            claim(isinstance(step, dict), spot + " : objet attendu")
            for field in ("load_each_N", "u_m", "stop_forces_N", "reaction_N",
                          "energy_J", "integrated_work_J"):
                claim(field in step, f"{spot} : champ {field} présent")
            finite(step, spot)
            load = num(step["load_each_N"], spot + "/load_each_N")
            claim(math.isclose(load, expected_load, rel_tol=1e-12, abs_tol=1e-12),
                  f"{spot} : charge du cycle attendue")
            a, b, stop_left, stop_right, reaction, energy = reference(load)
            displacements = step["u_m"]
            claim(isinstance(displacements, list) and len(displacements) == 2,
                  f"{spot} : deux déplacements de butées")
            u_left, u_right = [num(value, spot + "/u_m") for value in displacements]
            claim(abs(u_left - a * 1e-6) <= 1e-15 and abs(u_right - b * 1e-6) <= 1e-15,
                  f"{spot} : déplacements conformes aux branches analytiques")
            forces = step["stop_forces_N"]
            claim(isinstance(forces, list) and len(forces) == 2,
                  f"{spot} : deux efforts de butée")
            f_left, f_right = [num(value, spot + "/stop_forces_N") for value in forces]
            claim(abs(f_left - stop_left) <= 1e-9 and abs(f_right - stop_right) <= 1e-9,
                  f"{spot} : efforts de butée conformes à l’équilibre")
            claim(abs(num(step["reaction_N"], spot + "/reaction_N") - reaction) <= 1e-9,
                  f"{spot} : réaction d’appui conforme")
            energy_j = num(step["energy_J"], spot + "/energy_J")
            claim(abs(energy_j - energy) <= 1e-15,
                  f"{spot} : énergie stockée conforme à la référence")
            work += (load + previous_load) * ((u_left + u_right) - previous_sum) / 2
            integrated = num(step["integrated_work_J"], spot + "/integrated_work_J")
            claim(abs(integrated - work) <= 1e-15,
                  f"{spot} : travail intégré conforme aux déplacements du rapport")
            claim(abs(integrated - energy_j) <= 1e-15,
                  f"{spot} : travail intégré égal à l’énergie stockée")
            claim(abs(num(step["reaction_N"], spot + "/reaction_N")
                      + 2 * load - (f_left + f_right)) <= 1e-9,
                  f"{spot} : équilibre global vérifié")
            previous_load, previous_sum = load, u_left + u_right

    rows = []
    for j in range(13):
        p = f"levels/0/steps/{j}/"
        rows.append([
            d.n(key, p + "load_each_N", "f2"),
            d.n(key, p + "u_m/0", "f3", "micro"),
            d.n(key, p + "u_m/1", "f3", "micro"),
            d.n(key, p + "stop_forces_N/0", "f2"),
            d.n(key, p + "stop_forces_N/1", "f2"),
            d.n(key, p + "reaction_N", "f2"),
            d.n(key, p + "energy_J", "f3", "micro"),
            d.n(key, p + "integrated_work_J", "f3", "micro"),
        ])
    cycle_table = table(
        "Cycle de charge et réponse analytique au maillage le plus grossier",
        ["charge par point (N)", "déplacement gauche (µm)", "déplacement droit (µm)",
         "butée gauche (N)", "butée droite (N)", "réaction (N)",
         "énergie stockée (µJ)", "travail intégré (µJ)"],
        rows, d.ref(key))

    maxima_rows = []
    for i in range(8):
        p = f"levels/{i}/maxima/"
        maxima_rows.append([
            d.n(key, f"levels/{i}/elements"),
            d.n(key, p + "displacement_m", "s2"),
            d.n(key, p + "force_N", "s2"),
            d.n(key, p + "energy_J", "s2"),
            d.n(key, p + "work_J", "s2"),
            d.n(key, p + "equilibrium_N", "s2"),
            d.n(key, p + "penetration_m", "s2"),
            d.n(key, p + "complementarity_J", "s2"),
        ])
    maxima_table = table(
        "Écarts maximaux du rapport de contact par maillage",
        ["éléments", "déplacement (m)", "force (N)", "énergie (J)", "travail (J)",
         "équilibre (N)", "pénétration (m)", "complémentarité (J)"],
        maxima_rows, d.ref(key))

    figure_svg = contact_chart("fig-contact", raw["levels"][0]["steps"])
    return f"""
<section id="contact"><h2>Contact unilatéral à deux butées</h2>
<p>La barre élastique en deux moitiés mesure {d.lit("contact_note", "2 m")}, avec un
module de {d.lit("contact_note", "100 GPa")} et une section de {d.lit("contact_note", "100 mm²")} ;
chaque moitié a une raideur de {d.lit("contact_note", "10 N/µm")}. Deux charges égales F
poussent vers deux butées rigides sans frottement, de jeu initial {d.lit("contact_note", "1 µm")},
placées aux nœuds intermédiaire et droit. Les seuils de fermeture enregistrés valent
{d.n(key, "thresholds_N/0", "f3")} N et {d.n(key, "thresholds_N/1", "f0")} N.
Les déplacements a et b des nœuds intermédiaire et droit sont exprimés en µm,
les efforts en N et l’énergie W en µJ.</p>
<div class="eq">F ≤ 10/3 : a = F/5, b = 3F/10 &nbsp;·&nbsp;
10/3 ≤ F ≤ 10 : a = (F + 10)/20, b = 1 &nbsp;·&nbsp; F ≥ 10 : a = b = 1</div>
<div class="eq">R<sub>g</sub> = F − 10a + 10(b − a) &nbsp;·&nbsp;
R<sub>d</sub> = F − 10(b − a) &nbsp;·&nbsp; R<sub>appui</sub> = −10a &nbsp;·&nbsp;
W = 5[a² + (b − a)²]</div>
<p>Le cycle traverse les deux seuils à la montée et à la descente, puis la charge devient négative. À la charge maximale de {d.n(key, "levels/0/steps/5/load_each_N", "f0")} N
par point, les butées reprennent {d.n(key, "levels/0/steps/5/stop_forces_N/0", "f0")} N et
{d.n(key, "levels/0/steps/5/stop_forces_N/1", "f0")} N, la réaction d’appui vaut
{d.n(key, "levels/0/steps/5/reaction_N", "f0")} N, et l’énergie stockée atteint
{d.n(key, "levels/0/steps/5/energy_J", "f0", "micro")} µJ. Le travail intégré par trapèzes
entre les pas suit cette énergie à la tolérance du banc. Le rapport de référence
{d.ref(key)} provient du banc de validation {d.ref("contact_note")}.</p>
{cycle_table}
{figure_svg}
{maxima_table}
<p>Les maillages vont de {d.n(key, "levels/0/elements")} à {d.n(key, "levels/7/elements")} éléments.
Sur chaque intervalle, le travail est la force moyenne multipliée par la variation de
la somme des déplacements. Le champ analytique est affine par morceaux : tous les
maillages le représentent exactement. L’étude mesure donc la précision numérique et les
changements de contact, pas un ordre de convergence spatial. Le terme instantané
<span class="eq">F(a + b)</span> du solveur diffère de l’intégrale de travail le long du chemin.</p>
<h3>Précharge partagée entre libération dynamique et branche statique</h3>
<p>Un scénario séparé réutilise la même précharge élastique pour deux calculs indépendants :
une libération dynamique sans butée et une branche statique de contact avec une butée
placée à {d.lit("scenarios", "0,705")} mm. La précharge vaut {d.lit("scenarios", "4 968,12")} N
pour un déplacement imposé de {d.lit("scenarios", "0,47")} mm ; à charge double, la butée
reprend {d.lit("scenarios", "2 484,06")} N. Le calcul de contact contrôle la précharge puis
résout chaque équilibre sous les charges totales spécifiées ; seule la branche dynamique
utilise les déplacements comme condition initiale. Le scénario compare le champ initial
de la libération dynamique au champ statique maintenu et vérifie la conservation de
l'énergie en vibration. Un pas de précharge plastique est refusé, même après décharge
élastique {d.ref("scenarios")}.</p>
<pre>make -C contact contact
python3 -I contact/validation/measure.py --json contact/validation/results.new.json
python3 -I -m unittest discover -s contact/validation
make -C plastic plastic &amp;&amp; make -C contact contact &amp;&amp; make -C dynamics dynamics
PYTHONPATH=python python3 python/examples/preload_branches.py butee.vtu
PYTHONPATH=python python3 -m unittest discover -s python/tests -q</pre>
<p>La mesure écrit dans un fichier distinct (<code>contact/validation/results.new.json</code>) sans
écraser <code>contact/validation/results.json</code> ; la suite <code>unittest</code> exécute les
contrôles en mémoire sans relire ce fichier.</p>
<h3>Limites</h3>
<ul>
<li>Élasticité linéaire unidimensionnelle en petites déformations, butées rigides unilatérales sans frottement, uniquement du côté positif ; ni plasticité, ni dynamique, ni grandes déformations, ni pénalité.</li>
<li>Géométrie fixe et maillages réguliers ; le cycle mesure la précision et les transitions de contact, sans ordre de convergence spatial. L’équilibre de chaque pas est indépendant du chemin ; seule l’intégrale de travail en dépend.</li>
<li>La précharge partagée ne transfère qu’un champ élastique, sans état plastique, sans amortissement ni choc ; la branche dynamique part d’une vitesse initiale nulle.</li>
<li>Les empreintes des sources et du binaire sont locales à la plateforme ; l’article vérifie leur format et la cohérence des sorties sans figer ces empreintes.</li>
</ul>
</section>"""


def finite_strain(d):
    try:
        return _finite_strain(d)
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError) as exc:
        raise SystemExit("les résultats de la barre hyperélastique ne soutiennent plus cette phrase : "
                         + repr(exc))


def _finite_strain(d):
    key = "finite"
    raw = d.data(key)
    bar = ((1.0, 2e-4, 100e9), (1.5, 5e-5, 210e9), (0.5, 1e-4, 150e9))

    def num(value, where):
        claim(isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value), where + " : nombre fini attendu")
        return float(value)

    def fingerprint(value, where):
        claim(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None
              and value != "0" * 64, where + " : empreinte SHA-256 attendue")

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
            claim(math.isfinite(node), where + " : nombre fini attendu")
        else:
            claim(False, where + " : type JSON inattendu")

    def reference(force):
        displacement = energy = compliance = 0.0
        for length, area, young in bar:
            rigidity = area * young
            log_f = math.asinh(force / rigidity)
            stretch = math.exp(log_f)
            displacement += length * math.expm1(log_f)
            energy += length * (force * stretch - rigidity * log_f) / 2
            compliance += length * stretch / math.hypot(force, rigidity)
        return displacement, energy, 1 / compliance

    claim(isinstance(raw, dict), "le rapport hyperélastique est un objet JSON")
    for field in ("binary_sha256", "sources", "ramps"):
        claim(field in raw, f"le rapport hyperélastique contient le champ {field}")
    fingerprint(raw["binary_sha256"], "binaire barre hyperélastique")
    sources = raw["sources"]
    claim(isinstance(sources, dict), "les sources hyperélastiques forment un objet")
    required_sources = {"examples/python_client.py", "src/main.blood", "src/package.blood",
                        "validation/work.py", "workspace.blood"}
    claim(required_sources <= set(sources), "la provenance hyperélastique est complète")
    for name, digest in sources.items():
        claim(isinstance(name, str) and name and not name.startswith("/")
              and ".." not in name.split("/"), "chemin relatif de source hyperélastique")
        fingerprint(digest, "source hyperélastique " + name)
    finite(sources, key + "/sources")

    ramps = raw["ramps"]
    claim(isinstance(ramps, list) and len(ramps) == 2,
          "les deux rampes hyperélastiques sont présentes")
    expected_targets = [-1e7, 2e7]
    expected_intervals = [4, 8, 16, 32, 64, 128, 256]
    maxima_keys = {"force_N", "residual_N", "displacement_m", "stretch",
                   "energy_J", "tangent_N_m", "work_sum_J"}
    maxima_limits = {"force_N": 1e-3, "residual_N": 1e-3, "displacement_m": 1e-10,
                     "stretch": 1e-10, "energy_J": 1e-3, "tangent_N_m": 1e-3,
                     "work_sum_J": 1e-3}
    level_fields = ("intervals", "maxima", "work_J", "exact_energy_J",
                    "end_displacement_m", "relative_work_error", "max_iterations")
    for ramp_index, (ramp, target) in enumerate(zip(ramps, expected_targets)):
        where = f"finite/ramps/{ramp_index}"
        claim(isinstance(ramp, dict), where + " : objet attendu")
        for field in ("target_N", "levels"):
            claim(field in ramp, f"{where} : champ {field} présent")
        finite(ramp, where)
        force_target = num(ramp["target_N"], where + "/target_N")
        claim(math.isclose(force_target, target, rel_tol=1e-12, abs_tol=1e-9),
              f"{where} : effort de rampe attendu")
        ref_displacement, ref_energy, _ = reference(force_target)
        levels = ramp["levels"]
        claim(isinstance(levels, list) and len(levels) == len(expected_intervals),
              f"{where} : les sept niveaux de raffinement sont présents")
        previous_error = previous_end = previous_energy = None
        for level_index, (level, intervals) in enumerate(zip(levels, expected_intervals)):
            spot = f"{where}/levels/{level_index}"
            claim(isinstance(level, dict), spot + " : objet attendu")
            for field in level_fields:
                claim(field in level, f"{spot} : champ {field} présent")
            if level_index == 0:
                claim("order" not in level, spot + " : pas d’ordre au premier niveau")
            else:
                claim("order" in level, spot + " : ordre présent")
            finite(level, spot)
            claim(level["intervals"] == intervals, f"{spot} : nombre d’intervalles attendu")
            iterations = level["max_iterations"]
            claim(isinstance(iterations, int) and not isinstance(iterations, bool)
                  and 0 <= iterations <= 60, f"{spot} : itérations Newton dans la borne")
            work = num(level["work_J"], spot + "/work_J")
            exact_energy = num(level["exact_energy_J"], spot + "/exact_energy_J")
            displacement = num(level["end_displacement_m"], spot + "/end_displacement_m")
            relative = num(level["relative_work_error"], spot + "/relative_work_error")
            claim(work > 0 and exact_energy > 0 and relative >= 0,
                  f"{spot} : travail et énergie positifs")
            claim(abs(displacement - ref_displacement) <= 1e-9 + 1e-9 * abs(ref_displacement),
                  f"{spot} : déplacement de bout conforme à la loi inverse")
            claim(abs(exact_energy - ref_energy) <= 1e-6 + 1e-9 * abs(ref_energy),
                  f"{spot} : énergie exacte conforme à l’intégrale de la loi")
            claim(abs(relative - abs(work / exact_energy - 1)) <= 1e-12,
                  f"{spot} : erreur relative cohérente avec travail et énergie")
            maxima = level["maxima"]
            claim(isinstance(maxima, dict) and set(maxima) == maxima_keys,
                  f"{spot} : écarts maximaux complets")
            for name, limit in maxima_limits.items():
                value = num(maxima[name], f"{spot}/maxima/{name}")
                claim(0 <= value <= limit, f"{spot}/maxima/{name} : écart dans la tolérance")
            if previous_error is None:
                previous_end, previous_energy = displacement, exact_energy
            else:
                claim(relative < previous_error, f"{spot} : erreur de travail décroissante")
                order = num(level["order"], spot + "/order")
                expected_order = math.log2(previous_error / relative)
                claim(math.isclose(order, expected_order, rel_tol=1e-9, abs_tol=1e-12),
                      f"{spot} : ordre recalculé depuis les erreurs successives")
                claim(1.95 <= order <= 2.05, f"{spot} : ordre dans la plage admise")
                claim(abs(displacement - previous_end) <= 1e-12
                      and abs(exact_energy - previous_energy) <= 1e-6,
                      f"{spot} : même état final de référence")
            previous_error = relative

    def level_rows(ramp_index):
        p = f"ramps/{ramp_index}/levels/"
        out = []
        for i in range(7):
            q = f"{p}{i}/"
            out.append([
                d.n(key, q + "intervals"),
                d.n(key, q + "work_J", "f6"),
                d.n(key, q + "exact_energy_J", "f6"),
                d.n(key, q + "relative_work_error", "s4"),
                d.n(key, q + "order", "f5") if i else "—",
                d.n(key, q + "max_iterations"),
            ])
        return out

    head = ["intervalles", "travail (J)", "énergie exacte (J)", "erreur relative",
            "ordre", "itérations max."]
    compression = table("Travail cumulé en compression", head, level_rows(0), d.ref(key))
    traction = table("Travail cumulé en traction", head, level_rows(1), d.ref(key))
    maxima_rows = []
    for ramp_index, label in ((0, "compression"), (1, "traction")):
        p = f"ramps/{ramp_index}/levels/6/maxima/"
        maxima_rows.append([label] + [d.n(key, p + name, "s2") for name in
                                      ("force_N", "residual_N", "displacement_m", "stretch",
                                       "energy_J", "tangent_N_m", "work_sum_J")])
    maxima_table = table(
        "Écarts maximaux de la loi et de la tangente au maillage le plus fin",
        ["rampe", "force (N)", "résidu (N)", "déplacement (m)", "étirement",
         "énergie (J)", "tangente (N/m)", "somme des trapèzes (J)"],
        maxima_rows, d.ref(key))
    series = []
    for ramp_index, name in ((0, "compression"), (1, "traction")):
        points = [(row["intervals"], row["relative_work_error"])
                  for row in d.get(key, f"ramps/{ramp_index}/levels")]
        series.append((name, points))
    work_figure = loglog(
        "fig-travail",
        "Erreur relative du travail cumulé",
        "Erreur relative du travail des trapèzes par rapport à l’énergie exacte, en "
        "échelles logarithmiques, en fonction du nombre d’intervalles doublé à chaque "
        "niveau, pour la compression et la traction. Les pentes tendent vers −2, soit un ordre de quadrature de 2.",
        "nombre d’intervalles", "erreur relative", series)

    return f"""
<section id="grandes-deformations"><h2>Barre hyperélastique hétérogène à grandes déformations</h2>
<p>Trois éléments en série de longueurs, aires et modules élastiques distincts
subissent deux rampes indépendantes de déplacement imposé, déduites de la loi inverse :
une compression jusqu’à {d.n(key, "ramps/0/target_N", "f0", "mega")} MN et une traction
jusqu’à {d.n(key, "ramps/1/target_N", "f0", "mega")} MN. Pour chaque effort de référence N,
le déplacement de bout est imposé au solveur, qui ne reçoit que les déplacements et les
données des sections. Ses forces, réaction, résidu, étirements, travail et énergie sont
comparés à la solution analytique.</p>
<div class="eq">W(F) = E/4 (F² − 1 − 2 ln F) &nbsp;·&nbsp;
P(F) = E/2 (F − 1/F) &nbsp;·&nbsp; C(F) = E/2 (1 + 1/F²)</div>
<div class="eq">F = exp(asinh(N/R)) &nbsp;·&nbsp; R = EA &nbsp;·&nbsp;
k<sub>glob</sub> = [Σ L F / √(N² + R²)]⁻¹</div>
<p>L’étirement F est le rapport entre longueur actuelle et longueur initiale.
La contrainte nominale P (Pa) donne l’effort axial N = AP avec la section initiale A.
W est la densité d’énergie par volume initial (J/m³). La tangente C = dP/dF
reste strictement positive. Le diagnostic de travail cumule les trapèzes
dans le plan déplacement-effort ; le rapport le recalcule depuis les forces de sortie et
compare le travail final à l’énergie exacte. Le nombre d’intervalles est doublé de
{d.n(key, "ramps/0/levels/0/intervals")} à {d.n(key, "ramps/0/levels/6/intervals")}.
L’ordre observé est le logarithme en base deux du rapport des erreurs relatives
successives ; la plage admise par le banc est de {d.lit("finite_note", "1,95")} à
{d.lit("finite_note", "2,05")} {d.ref("finite_note")}.</p>
{compression}
{traction}
{work_figure}
<p>Au dernier doublement du nombre d’intervalles, l’ordre de quadrature vaut
{d.n(key, "ramps/0/levels/6/order", "f5")} en compression et
{d.n(key, "ramps/1/levels/6/order", "f5")} en traction. Les écarts maximaux de la loi et de
la tangente restent sous les tolérances absolues du banc : {d.lit("finite_note", "10⁻¹⁰ m")}
en déplacement, {d.lit("finite_note", "10⁻¹⁰")} en étirement,
{d.lit("finite_note", "10⁻³ N")} sur les efforts et résidus,
{d.lit("finite_note", "10⁻³ N/m")} sur la tangente et {d.lit("finite_note", "10⁻³ J")}
sur l’énergie et la reproduction de la somme des trapèzes. Le rapport {d.ref(key)} consigne les écarts et les empreintes des sources et du binaire.</p>
{maxima_table}
<p>Le maillage reste fixe : ce test porte sur la quadrature du travail, pas sur une
convergence spatiale. Les états extrêmes sont des essais numériques de la loi
unidimensionnelle, sans prétention de représenter le domaine élastique réel d’un métal.</p>
<h3>Reproduction</h3>
<pre>make -C finite_strain finite_strain
python3 -I finite_strain/validation/work.py --json finite_strain/validation/results.new.json
python3 -I -m unittest discover -s finite_strain/validation</pre>
<p>La mesure écrit dans un fichier distinct (<code>finite_strain/validation/results.new.json</code>) sans
écraser <code>finite_strain/validation/results.json</code> ; la suite <code>unittest</code> exécute les
contrôles en mémoire sans relire ce fichier.</p>
<h3>Limites</h3>
<ul>
<li>Barre unidimensionnelle hyperélastique réversible en série, sans plasticité, endommagement, thermique, dynamique ni contact ; les rampes sont imposées par déplacement.</li>
<li>Maillage fixe à trois éléments hétérogènes : l’ordre mesuré est celui de la quadrature temporelle du travail, pas celui d’une discrétisation spatiale.</li>
<li>Les efforts extrêmes testent la loi unidimensionnelle sans décrire le domaine élastique réel d’un métal ; près de l’effondrement total, la formulation nodale perd de la précision relative.</li>
<li>Les empreintes des sources et du binaire dépendent du moteur et de la plateforme ; les écarts d’arrondi sont contrôlés par des bornes, jamais figés à une valeur exacte.</li>
</ul>
</section>"""


def cohesive_chart(ident, history, midpoint_index):
    """Effort-déplacement du trajet fidèle, décharges comprises, avec le point médian."""
    xs = [row["displacement_m"] * 1e6 for row in history]
    ys = [row["force_N"] for row in history]
    peak = max(range(len(history)), key=lambda index: history[index]["force_N"])
    rupture = next(index for index, row in enumerate(history)
                   if row["force_N"] <= 1e-12 and row["opening_m"] >= 1e-3 - 1e-12)
    height, left, right, top, bottom = 340, 74, 620, 26, 270
    xlo, xhi = -40.0, 1200.0
    ylo, yhi = -60.0, 1080.0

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
    # Aire du triangle de rupture, égale à la dissipation finale.
    body.append(
        f'<polygon class="shade" points="{px(0):.1f},{py(0):.1f} '
        f'{px(xs[peak]):.1f},{py(ys[peak]):.1f} {px(xs[rupture]):.1f},{py(0):.1f}">'
        f'<title>Triangle de rupture, dissipation finale</title></polygon>')
    for value in ticks(ylo, yhi):
        y = py(value)
        body.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>'
                    f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{short(value)}</text>')
    for value in ticks(xlo, xhi):
        x = px(value)
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}"/>'
                    f'<text x="{x:.1f}" y="{bottom + 18}" text-anchor="middle">{short(value)}</text>')
    body.append(
        f'<text x="{(left + right) / 2:.0f}" y="{height - 8}" text-anchor="middle">'
        f'déplacement imposé D (µm, 1 µm = 10⁻⁶ m)</text>'
        f'<text transform="translate(14 {(top + bottom) / 2:.0f}) rotate(-90)" '
        f'text-anchor="middle">effort axial N (N)</text>')
    line = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
    body.append(f'<polyline class="line s1" points="{line}"/>')
    for step_index, (row, x, y) in enumerate(zip(history, xs, ys), 1):
        body.append(
            f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.5" class="mark s1" '
            f'data-y="{row["force_N"]!r}"><title>trajet fidèle, état {step_index} : '
            f'{x:.1f} µm, {y:.3f} N, dommage {row["damage"]:.4f}, '
            f'dissipation {row["dissipated_J"]:.4f} J</title></circle>')
    mid = history[midpoint_index]
    body.append(
        f'<circle cx="{px(xs[midpoint_index]):.1f}" cy="{py(ys[midpoint_index]):.1f}" r="7" '
        f'class="mark s2" data-y="{mid["force_N"]!r}">'
        f'<title>point médian : {xs[midpoint_index]:.0f} µm, {ys[midpoint_index]:.0f} N</title></circle>')
    for index, label, dx, dy in (
            (peak, "pic", -8, -10), (midpoint_index, "médian", 8, 16),
            (rupture, "rupture", -8, -10)):
        tx, ty = px(xs[index]), py(ys[index])
        anchor = "end" if dx < 0 else "start"
        body.append(f'<text x="{tx + dx:.1f}" y="{ty + dy:.1f}" text-anchor="{anchor}">'
                    f'{esc(label)} ({xs[index]:.0f} µm, {ys[index]:.0f} N)</text>')
    return figure(
        ident,
        "Effort-déplacement du trajet fidèle avec décharges",
        "Courbe effort-déplacement de la barre à interface cohésive. Le déplacement imposé D "
        "est en micromètres, avec 1 µm = 10⁻⁶ m ; l’effort axial N est en newtons. Le trajet "
        "fidèle complet comprend les décharges et recharges sécantes, de l’origine au pic, au "
        "point médian puis à la rupture. L’aire du triangle de rupture vaut la dissipation "
        "finale. Le point médian est marqué sur la courbe.",
        "".join(body), height, ["trajet fidèle avec décharges", "point médian"], True)


def cohesive(d):
    try:
        return _cohesive(d)
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError) as exc:
        raise SystemExit("les résultats cohésifs ne soutiennent plus cette phrase : "
                         + repr(exc))


def _cohesive(d):
    key = "cohesive"
    raw = d.data(key)
    length_m, area_m2, young_pa = 1.0, 1e-4, 1e11
    stiffness_pa_m, strength_pa, gc_j_m2 = 1e12, 1e7, 5000.0
    k_bar = young_pa * area_m2 / length_m
    a_k = area_m2 * stiffness_pa_m
    w0 = strength_pa / stiffness_pa_m
    wc = 2 * gc_j_m2 / strength_pa
    fracture_work = area_m2 * gc_j_m2
    peak_force = strength_pa * area_m2

    def num(value, where):
        claim(isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value), where + " : nombre fini attendu")
        return float(value)

    def fingerprint(value, where):
        claim(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None
              and value != "0" * 64, where + " : empreinte SHA-256 attendue")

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
            claim(math.isfinite(node), where + " : nombre fini attendu")
        else:
            claim(False, where + " : type JSON inattendu")

    claim(isinstance(raw, dict), "le rapport cohésif est un objet JSON")
    claim(set(raw) == {"binary_sha256", "sources", "levels"},
          "le rapport cohésif contient le binaire, les sources et les niveaux")
    finite(raw, key)
    fingerprint(raw["binary_sha256"], "binaire cohésif")
    sources = raw["sources"]
    claim(isinstance(sources, dict), "les sources cohésives forment un objet")
    required_sources = {
        "benchmarks/cohesive/check.py", "benchmarks/cohesive/measure.py",
        "benchmarks/cohesive/reference.py", "damage/examples/python_client.py",
        "damage/src/main.blood", "damage/src/package.blood", "damage/workspace.blood",
    }
    claim(set(sources) == required_sources, "la provenance cohésive est complète et sans surplus")
    for name, digest in sources.items():
        claim(isinstance(name, str) and name and not name.startswith("/")
              and ".." not in name.split("/"), "chemin relatif de source cohésive")
        fingerprint(digest, "source cohésive " + name)
        path = d.root / name
        if path.is_file():
            claim(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                  "l'empreinte de la source cohésive correspond au fichier publié : " + name)

    steps = {"jump_to_failure": 4, "partial_reloads": 11, "midpoint": 11,
             **{f"subdivide_{n}": 16 * n + 1 for n in (1, 2, 4, 8, 16, 32, 64)}}
    expected_paths = {"jump_to_failure", "partial_reloads", "midpoint", "subdivide_1",
                      "subdivide_2", "subdivide_4", "subdivide_8", "subdivide_16",
                      "subdivide_32", "subdivide_64"}
    limits = {"force_n": 1e-7, "reaction_n": 1e-7, "opening_m": 1e-13, "damage": 1e-10,
              "stored_j": 1e-10, "dissipated_j": 1e-10, "work_j": 1e-10,
              "balance_j": 1e-10, "displacement_m": 1e-13}
    checkpoints = (
        (0, 0, 0, 0, 0),
        (55, 5, 500, 0, 0),
        (110, 10, 1000, 0, 0),
        (555, 505, 500, 100 / 101, 250000),
        (277.5, 252.5, 250, 100 / 101, 250000),
        (0, 0, 0, 100 / 101, 250000),
        (555, 505, 500, 100 / 101, 250000),
        (1000, 1000, 0, 1, 500000),
        (1150, 1150, 0, 1, 500000),
        (0, 0, 0, 1, 500000),
        (55, 55, 0, 1, 500000),
    )
    trapezoid_expected = {"jump_to_failure": 0.0, "partial_reloads": 0.07,
                          "midpoint": fracture_work, "subdivide_1": fracture_work}
    levels = raw["levels"]
    claim(isinstance(levels, list) and len(levels) == 3, "les trois maillages cohésifs sont présents")
    claim([level.get("sections") for level in levels if isinstance(level, dict)] == [2, 8, 32],
          "les maillages cohésifs sont deux, huit et trente-deux sections")
    total_states = 0
    for level_index, level in enumerate(levels):
        where = f"{key}/levels/{level_index}"
        claim(isinstance(level, dict) and set(level) == {"sections", "paths"},
              where + " : sections et trajets attendus")
        paths = level["paths"]
        claim(isinstance(paths, dict) and set(paths) == expected_paths,
              where + " : les dix trajets cohésifs sont présents")
        level_states = 0
        for name, path in paths.items():
            spot = f"{where}/paths/{name}"
            claim(isinstance(path, dict), spot + " : objet attendu")
            fields = {"steps", "maxima", "final_dissipation_J", "final_work_J"}
            if steps[name] <= 17:
                fields = fields | {"history"}
            claim(set(path) == fields, spot + " : champs attendus")
            finite(path, spot)
            claim(path["steps"] == steps[name] and type(path["steps"]) is int,
                  f"{spot} : nombre d’états attendu")
            level_states += path["steps"]
            final_dissipation = num(path["final_dissipation_J"], spot + "/final_dissipation_J")
            final_work = num(path["final_work_J"], spot + "/final_work_J")
            claim(math.isclose(final_dissipation, fracture_work, rel_tol=1e-12, abs_tol=1e-12),
                  f"{spot} : dissipation finale conforme à l’aire de rupture")
            claim(math.isclose(final_work, fracture_work, rel_tol=1e-12, abs_tol=1e-12)
                  and abs(final_work - final_dissipation) <= 1e-12,
                  f"{spot} : travail final exact égal à la dissipation")
            maxima = path["maxima"]
            claim(isinstance(maxima, dict) and set(maxima) == set(limits),
                  f"{spot} : écarts maximaux complets")
            for field, limit in limits.items():
                value = num(maxima[field], f"{spot}/maxima/{field}")
                claim(0 <= value <= limit, f"{spot}/maxima/{field} : écart dans la tolérance")
            if "history" not in path:
                continue
            history = path["history"]
            claim(isinstance(history, list) and len(history) == path["steps"],
                  f"{spot} : historique complet")
            previous_dissipation = previous_damage = 0.0
            for index, row in enumerate(history):
                at = f"{spot}/history/{index}"
                claim(isinstance(row, dict) and set(row) == {
                    "displacement_m", "opening_m", "force_N", "damage",
                    "stored_J", "dissipated_J", "work_J"}, at + " : champs attendus")
                finite(row, at)
                displacement = num(row["displacement_m"], at + "/displacement_m")
                opening = num(row["opening_m"], at + "/opening_m")
                force = num(row["force_N"], at + "/force_N")
                damage = num(row["damage"], at + "/damage")
                stored = num(row["stored_J"], at + "/stored_J")
                dissipated = num(row["dissipated_J"], at + "/dissipated_J")
                work = num(row["work_J"], at + "/work_J")
                claim(abs((displacement - opening) - force / k_bar) <= 1e-12,
                      at + " : ouverture déduite de la série barre et interface")
                claim(abs(stored - force * displacement / 2) <= 1e-12,
                      at + " : énergie stockée élastique et sécante")
                claim(abs(work - stored - dissipated) <= 1e-12,
                      at + " : bilan travail, énergie stockée et dissipation")
                claim(-1e-12 <= opening and -1e-12 <= displacement
                      and -1e-9 <= force <= peak_force + 1e-7,
                      at + " : ouverture, déplacement et effort physiques")
                claim(-1e-12 <= damage <= 1 + 1e-12 and -1e-12 <= dissipated <= fracture_work + 1e-12,
                      at + " : dommage et dissipation bornés")
                claim(damage >= previous_damage - 1e-12
                      and dissipated >= previous_dissipation - 1e-12,
                      at + " : dommage et dissipation monotones")
                if opening > 1e-15:
                    secant_damage = 1 - force / (a_k * opening)
                    claim(abs(damage - secant_damage) <= 1e-9,
                          at + " : dommage déduit de la raideur sécante")
                if opening >= wc - 1e-12:
                    claim(force <= 1e-9, at + " : traction nulle après rupture complète")
                previous_damage, previous_dissipation = damage, dissipated
            trap = sum((b["displacement_m"] - a["displacement_m"])
                       * (b["force_N"] + a["force_N"]) / 2
                       for a, b in zip(history, history[1:]))
            claim(math.isclose(trap, trapezoid_expected[name], rel_tol=1e-9, abs_tol=1e-9),
                  f"{spot} : travail des trapèzes sur les états demandés")
            claim(abs(history[-1]["dissipated_J"] - final_dissipation) <= 1e-12
                  and abs(history[-1]["work_J"] - final_work) <= 1e-12,
                  f"{spot} : état final conforme aux totaux")
            if name == "midpoint":
                claim(len(history) == len(checkpoints), spot + " : points médians attendus")
                for index, (row, expected) in enumerate(zip(history, checkpoints)):
                    displacement, opening, force, damage, loss = expected
                    at = f"{spot}/history/{index}"
                    for field, actual, target, tol in (
                            ("displacement_m", row["displacement_m"], displacement * 1e-6, 1e-12),
                            ("opening_m", row["opening_m"], opening * 1e-6, 1e-12),
                            ("force_N", row["force_N"], force, 1e-9),
                            ("damage", row["damage"], damage, 1e-12),
                            ("dissipated_J", row["dissipated_J"], loss * 1e-6, 1e-12),
                            ("stored_J", row["stored_J"], force * displacement * 0.5e-6, 1e-12),
                            ("work_J", row["work_J"],
                             (force * displacement / 2 + loss) * 1e-6, 1e-12)):
                        claim(abs(actual - target) <= tol,
                              f"{at}/{field} : point de référence médian")
        claim(level_states == 2065, where + " : 2 065 états")
        total_states += level_states
    claim(total_states == 6195, "les trois maillages totalisent 6 195 états")

    def path_row(name):
        base = f"levels/0/paths/{name}/"
        return [f"<code>{esc(name)}</code>", d.n(key, base + "steps"),
                d.n(key, base + "final_dissipation_J", "f2"),
                d.n(key, base + "final_work_J", "f2"),
                d.n(key, base + "maxima/force_n", "s3")]

    order = ("jump_to_failure", "partial_reloads", "midpoint", "subdivide_1",
             "subdivide_2", "subdivide_4", "subdivide_8", "subdivide_16",
             "subdivide_32", "subdivide_64")
    path_table = table(
        "Trajets cohésifs et écarts maximaux au maillage à deux sections",
        ["trajet", "états demandés", "dissipation finale (J)", "travail final (J)",
         "écart max. effort (N)"],
        [path_row(name) for name in order], d.ref(key))
    faithful = d.get(key, "levels/0/paths/subdivide_1/history")
    midpoint_index = 7
    history_rows = []
    for index, row in enumerate(faithful):
        base = f"levels/0/paths/subdivide_1/history/{index}/"
        history_rows.append([
            d.n(key, base + "displacement_m", "f1", "micro"),
            d.n(key, base + "opening_m", "f1", "micro"),
            d.n(key, base + "force_N", "f1"),
            d.n(key, base + "damage", "f4"),
            d.n(key, base + "dissipated_J", "f3"),
            d.n(key, base + "work_J", "f4"),
        ])
    history_table = table(
        "Trajet fidèle avec décharges, états successifs",
        ["D (µm)", "ouverture (µm)", "effort (N)", "dommage", "dissipation (J)", "travail (J)"],
        history_rows, d.ref(key))
    chart = cohesive_chart("fig-cohesive", faithful, midpoint_index)
    work_rows = []
    for name, trap in (("jump_to_failure", "0"), ("partial_reloads", "0,07"),
                       ("midpoint", "0,5"), ("subdivide_1", "0,5")):
        base = f"levels/0/paths/{name}/"
        work_rows.append([f"<code>{esc(name)}</code>", d.n(key, base + "steps"),
                          d.n(key, base + "final_work_J", "f2"),
                          d.lit("cohesive_ref", trap)])
    work_table = table(
        "Travail exact et trapèzes sur les seuls états demandés",
        ["trajet", "états demandés", "travail exact (J)", "trapèzes (J)"],
        work_rows, d.ref("cohesive_ref"))
    source_rows = [[f"<code>{esc(name)}</code>",
                    f'<code>{d.lit(key, digest[:16])}</code>']
                   for name, digest in sorted(raw["sources"].items())]
    source_table = table(
        "Sources et débuts d’empreintes du rapport cohésif",
        ["source", "début d’empreinte"], source_rows, d.ref(key))
    binary_prefix = d.lit(key, raw["binary_sha256"][:16])
    mid = "levels/0/paths/midpoint/history/3/"
    return f"""
<section id="cohesive"><h2>Endommagement irréversible et rupture cohésive en mode I</h2>
<p>Une barre élastique de longueur {d.lit("cohesive_ref", "1 m")} et de section
{d.lit("cohesive_ref", "100 mm²")}, de module {d.lit("cohesive_ref", "100 GPa")}, comporte une
interface cohésive fixe en son centre. Sa raideur surfacique vaut
{d.lit("cohesive_ref", "10¹² Pa/m")}, sa traction maximale {d.lit("cohesive_ref", "10 MPa")} et
son énergie de rupture {d.lit("cohesive_ref", "5 000 J/m²")}. La traction décroît linéairement
après le pic ; le dommage est irréversible et les décharges suivent la sécante entre l’origine
et le maximum atteint. La compression referme l’interface sans restaurer sa résistance.</p>
<div class="eq">t(w) = K w avant w₀ ; t(w) = f_t (w_c − w)/(w_c − w₀) sur la branche adoucissante ;
t(w) = 0 après rupture</div>
<div class="eq">w₀ = f_t / K = 10 µm · w_c = 2 G_c / f_t = 1 000 µm · G_f = A G_c = 0,5 J</div>
<div class="eq">d = 1 − K_sec(w_max) / K · D_cum = A G_c (w_max − w₀)/(w_c − w₀) ·
W = U_bar + U_int + D_cum</div>
<div class="eq">D = C_el N + w · C_el = L/(A E) · stabilité sous déplacement : C_el k_s &lt; 1</div>
<div class="eq">1 µm = 10⁻⁶ m · 1 mm = 10⁻³ m · 1 mm² = 10⁻⁶ m² · 1 MPa = 10⁶ Pa · 1 J = 10⁶ µJ</div>
<p>Les dix trajets sont répétés sur trois maillages de {d.n(key, "levels/0/sections")},
{d.n(key, "levels/1/sections")} et {d.n(key, "levels/2/sections")} sections élastiques, soit
{d.lit("cohesive_ref", "6 195 états")} mesurés. Les seuils absolus portent sur
{d.lit("cohesive_ref", "10⁻⁷ N")} pour les efforts et réactions,
{d.lit("cohesive_ref", "10⁻¹³ m")} pour les déplacements et ouvertures,
{d.lit("cohesive_ref", "10⁻¹⁰ J")} pour les énergies et {d.lit("cohesive_ref", "10⁻¹⁰")} pour le
dommage. Les sections restent élastiques et l’interface reste au centre. La loi bilinéaire, la
stabilité et les limites de cette interface sont celles décrites dans {d.ref("damage_note")}.</p>
{path_table}
<p>Le trajet médian vérifie notamment le dommage {d.lit("cohesive_ref", "100/101")} pour une
ouverture de {d.lit("cohesive_ref", "505 µm")}. À ce point, le déplacement imposé vaut
{d.n(key, mid + "displacement_m", "f0", "micro")} µm, l’ouverture
{d.n(key, mid + "opening_m", "f0", "micro")} µm, l’effort {d.n(key, mid + "force_N", "f0")} N,
le dommage {d.n(key, mid + "damage", "f4")}, la dissipation
{d.n(key, mid + "dissipated_J", "f2")} J soit {d.n(key, mid + "dissipated_J", "f0", "micro")} µJ,
l’énergie stockée {d.n(key, mid + "stored_J", "f5")} J et le travail
{d.n(key, mid + "work_J", "f5")} J. La dissipation finale atteint
{d.n(key, "levels/0/paths/midpoint/final_dissipation_J", "f2")} J, soit
{d.n(key, "levels/0/paths/midpoint/final_dissipation_J", "f0", "micro")} µJ, pour une ouverture
ultime de {d.lit("cohesive_ref", "1 000 µm")} et une ouverture au pic de
{d.lit("cohesive_ref", "10 µm")}.</p>
{chart}
<p>Le trajet fidèle complet, découplé en décharges et recharges, occupe le tableau suivant. Les
unités y sont explicites : déplacement et ouverture en micromètres, effort en newtons,
dissipation et travail en joules ; la conversion vers les unités SI de base figure sous les
équations.</p>
{history_table}
<p>Le travail exact n’est pas la somme des trapèzes entre les seuls états demandés lorsque des
changements de pente sont omis. Les deux trajets grossiers donnent respectivement
{d.lit("cohesive_ref", "0")} et {d.lit("cohesive_ref", "0,07")} J au lieu de
{d.lit("cohesive_ref", "0,5")} J. Le trajet médian et la subdivision fidèle retrouvent
{d.lit("cohesive_ref", "0,5")} J par les trapèzes.</p>
{work_table}
<p>Le binaire mesuré porte l’empreinte {binary_prefix} et le rapport consigne celles de ses sept
sources. La construction vérifie le format des empreintes, refuse une valeur nulle et contrôle
la concordance des fichiers présents.</p>
{source_table}
<h3>Reproduction</h3>
<pre>make -C damage check test
python3 -I benchmarks/cohesive/measure.py --json /tmp/cohesive.json
python3 -I -m unittest discover -s benchmarks/cohesive
python3 -I -m unittest discover -s benchmarks/cohesive -p test_reference.py</pre>
<p>Le test de référence vérifie les identités analytiques sans binaire ; la seconde commande
rejoue les trajets sur le moteur Blood et écrit dans un fichier distinct (<code>/tmp/cohesive.json</code>)
sans écraser le rapport de référence <code>benchmarks/cohesive/results.json</code>. La suite
<code>unittest</code> exécute les contrôles en mémoire sans relire <code>/tmp/cohesive.json</code>.</p>
<h3>Limites</h3>
<ul>
<li>Barre unidimensionnelle en petites déformations, sections linéairement élastiques, interface
unique fixe en mode I : aucune propagation spatiale, aucun champ d’endommagement réparti.</li>
<li>Loi bilinéaire adoucissante avec décharges sécantes et compression refermante ; ni plasticité,
ni viscosité, ni dynamique, ni couplage thermique, ni chargement mixte.</li>
<li>Stabilité sous déplacement seulement, avec rejet du retour arrière élastique lorsque la
condition de stabilité est atteinte ; ni contrôle en effort, ni longueur d’arc.</li>
<li>Les trois maillages répètent la même histoire et ne mesurent aucun ordre de convergence
spatial.</li>
</ul>
</section>"""


def render(root=ROOT):
    d = Doc(root)
    for key in [k for k in SOURCES if k.startswith("public")]:
        del SOURCES[key]
    check_integrated_bending(d)
    # L'ordre des sections fixe la numérotation des sources.
    sections = [intro(d), model(d), convergence(d), thermoelastic(d), bilayer(d), plastic(d), chain(d),
                dynamics(d), contact(d), finite_strain(d), cohesive(d), scale(d), costs(d), solvers(d),
                cast3m(d), outlook(d)]
    sections.append(reproduce(d))
    toc = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in
                  re.findall(r'<section id="([^"]+)"><h2>(.*?)</h2>', "".join(sections), re.S)
                  for t in [re.sub(r"<[^>]+>", "", t)])
    page = f"""<!DOCTYPE html>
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
    check_source_commands(d.used, page)
    return page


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
