#!/usr/bin/env python3
"""Adaptateur ligne de commande de l'éditeur de modèle Catory.

Usage depuis la racine du dépôt :

    python3 ui/editor/run.py import MSH --unit m|mm --E PA --nu NU \
        --thickness M --model MODEL.json [--plane MODEL.txt] [--hypothesis plane_stress|plane_strain]
    python3 ui/editor/run.py export MODEL.json MODEL.txt
    python3 ui/editor/run.py validate MODEL.json [--check-conformity] [--svg OUT.svg]
    python3 ui/editor/run.py edit MODEL.json --ops OPS.json --out OUT.json [--plane OUT.txt]
    python3 ui/editor/run.py solve MODEL.json FACTOR RESULT.txt \
        [--bundle BUNDLE.json --role A|B|single]
    python3 ui/editor/run.py verify-bundle --model MODEL.json --factor FACTOR \
        --bundle BUNDLE.json [--role A|B|single] [--result RESULT.txt] \
        [--extract OUT.txt] [--check-mechanics]
    python3 ui/editor/run.py verify-ab --model-a MA --factor-a FA --bundle-a BA \
        --model-b MB --factor-b FB --bundle-b BB [--result-a RA] [--result-b RB] \
        [--extract-a XA] [--extract-b XB] [--comparison DELTA.csv [--match-exact]] \
        [--check-mechanics]

Mêmes conventions que `ui/bridge/run.py` : code 0 et stdout vide en succès,
diagnostic français sur stderr et code non nul en erreur, écriture atomique
sans fichier partiel ni modification de la cible existante en cas d'échec.
"""

import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    DEFAULT_HYPOTHESIS,
    EditorError, EditorModel, OutputError, edit_command, import_gmsh, length_scale,
    require_interface_conformity, write_conformity_svg,
)
from ui.editor.model import (  # noqa: E402
    _atomic_write_many, _number_text,
)


class UsageError(EditorError):
    """Arguments de ligne de commande invalides."""


def _parse_number(text, label):
    return _number_text(text, label, EditorError)


def _same_target(first, second):
    try:
        if os.path.samefile(first, second):
            return True
    except OSError:
        pass
    try:
        left = Path(first).resolve(strict=False)
        right = Path(second).resolve(strict=False)
    except (OSError, RuntimeError):
        left = Path(os.path.abspath(first))
        right = Path(os.path.abspath(second))
    return left == right


def _refuse_collisions(paths):
    for index, (first_label, first) in enumerate(paths):
        for second_label, second in paths[index + 1:]:
            if _same_target(first, second):
                raise OutputError(
                    f"collision de chemins : {first_label} {first!r} et "
                    f"{second_label} {second!r} désignent le même fichier")


def _parse_import(args):
    if not args:
        raise UsageError("maillage MSH manquant")
    msh = args[0]
    options = {"--unit": None, "--E": None, "--nu": None,
               "--thickness": None, "--model": None, "--plane": None,
               "--hypothesis": None}
    index = 1
    while index < len(args):
        key = args[index]
        if key not in options:
            raise UsageError(f"option inconnue : {key!r}")
        if options[key] is not None:
            raise UsageError(f"option en double : {key}")
        if index + 1 >= len(args):
            raise UsageError(f"valeur manquante pour {key}")
        options[key] = args[index + 1]
        index += 2
    for required in ("--unit", "--E", "--nu", "--thickness", "--model"):
        if options[required] is None:
            raise UsageError(f"option obligatoire manquante : {required}")
    unit = options["--unit"]
    if unit not in ("m", "mm"):
        raise EditorError(
            f"unité de longueur invalide : {unit!r} "
            "(attendu explicitement : m ou mm)")
    length_scale(unit)
    young = _parse_number(options["--E"], "--E")
    nu = _parse_number(options["--nu"], "--nu")
    thickness = _parse_number(options["--thickness"], "--thickness")
    return {
        "msh": msh,
        "unit": unit,
        "E_Pa": young,
        "nu": nu,
        "thickness_m": thickness,
        "hypothesis": (DEFAULT_HYPOTHESIS if options["--hypothesis"] is None
                       else options["--hypothesis"]),
        "model": options["--model"],
        "plane": options["--plane"],
    }


def _options(args, required, optional=(), flags=()):
    allowed = set(required) | set(optional) | set(flags)
    flag_set = set(flags)
    options = {}
    index = 0
    while index < len(args):
        key = args[index]
        if key not in allowed:
            raise UsageError(f"option inconnue : {key!r}")
        if key in options:
            raise UsageError(f"option répétée : {key}")
        if key in flag_set:
            options[key] = True
            index += 1
            continue
        if index + 1 == len(args) or not args[index + 1] or args[index + 1].startswith("--"):
            raise UsageError(f"valeur manquante pour {key}")
        options[key] = args[index + 1]
        index += 2
    for key in required:
        if key not in options:
            raise UsageError(f"option manquante : {key}")
    if "--role" in options:
        from ui.editor.provenance import PROVENANCE_ROLES
        if options["--role"] not in PROVENANCE_ROLES:
            raise UsageError("--role attend A, B ou single")
    return options


def run(argv):
    if not argv:
        raise UsageError("commande manquante (import, export, validate, edit, solve, "
                         "verify-bundle ou verify-ab)")
    command = argv[0]
    if command == "import":
        parsed = _parse_import(argv[1:])
        outputs = [("sortie modèle", parsed["model"])]
        if parsed["plane"] is not None:
            outputs.append(("sortie plane", parsed["plane"]))
        _refuse_collisions([("maillage source", parsed["msh"]), *outputs])
        model = import_gmsh(
            parsed["msh"], unit=parsed["unit"], E_Pa=parsed["E_Pa"],
            nu=parsed["nu"], thickness_m=parsed["thickness_m"],
            hypothesis=parsed["hypothesis"])
        # Valider et préparer les deux sorties avant toute écriture.
        items = [(parsed["model"], model.to_json().encode("utf-8"))]
        if parsed["plane"] is not None:
            items.append((
                parsed["plane"],
                model.to_plane_text().encode("ascii")))
        _atomic_write_many(items, OutputError)
        return
    if command == "export":
        if len(argv) != 3:
            raise UsageError(
                "usage attendu : export MODEL.json MODEL.txt")
        _refuse_collisions([
            ("modèle source", argv[1]),
            ("sortie plane", argv[2]),
        ])
        model = EditorModel.load(argv[1])
        model.write_plane(argv[2])
        return
    if command == "validate":
        if "--svg" not in argv[1:]:
            if (len(argv) not in (2, 3) or not argv[1] or argv[1].startswith("--")
                    or (len(argv) == 3 and argv[2] != "--check-conformity")):
                raise UsageError("usage attendu : validate MODEL.json [--check-conformity]")
            model = EditorModel.load(argv[1])
            if len(argv) == 3:
                require_interface_conformity(model)
            return
        if len(argv) < 2 or not argv[1] or argv[1].startswith("--"):
            raise UsageError(
                "usage attendu : validate MODEL.json [--check-conformity] [--svg OUT.svg]")
        opts = _options(argv[2:], (), ("--svg",), flags=("--check-conformity",))
        svg_path = opts["--svg"]
        _refuse_collisions([("modèle source", argv[1]), ("sortie SVG", svg_path)])
        model = EditorModel.load(argv[1])
        issues = write_conformity_svg(model, svg_path)
        if opts.get("--check-conformity"):
            from ui.editor.conformity import _raise_if_issues
            _raise_if_issues(issues)
        return
    if command == "edit":
        if len(argv) < 2 or not argv[1] or argv[1].startswith("--"):
            raise UsageError(
                "usage attendu : edit MODEL.json --ops OPS.json --out OUT.json [--plane OUT.txt]")
        opts = _options(argv[2:], ("--ops", "--out"), ("--plane",))
        edit_command(argv[1], opts["--ops"], opts["--out"],
                     plane_path=opts.get("--plane"))
        return
    if command == "solve":
        if len(argv) < 4:
            raise UsageError(
                "usage attendu : solve MODEL.json FACTOR RESULT.txt")
        from ui.editor.solve import solve_command
        if len(argv) == 4:
            solve_command(argv[1], argv[2], argv[3])
        else:
            opts = _options(argv[4:], ("--bundle", "--role"))
            solve_command(argv[1], argv[2], argv[3],
                          bundle_path=opts["--bundle"], role=opts["--role"])
        return
    if command == "verify-bundle":
        from ui.editor.provenance import verify_bundle
        opts = _options(argv[1:], ("--model", "--factor", "--bundle"),
                        ("--role", "--result", "--extract"),
                        flags=("--check-mechanics",))
        verify_bundle(opts["--bundle"], model_path=opts["--model"],
                      factor_text=opts["--factor"], expected_role=opts.get("--role"),
                      result_path=opts.get("--result"), extract_path=opts.get("--extract"),
                      check_mechanics=bool(opts.get("--check-mechanics", False)))
        return
    if command == "verify-ab":
        from ui.editor.provenance import verify_ab
        opts = _options(argv[1:], ("--model-a", "--factor-a", "--bundle-a",
                                   "--model-b", "--factor-b", "--bundle-b"),
                        ("--result-a", "--result-b", "--extract-a", "--extract-b",
                         "--comparison"),
                        flags=("--match-exact", "--check-mechanics"))
        match_exact = bool(opts.get("--match-exact", False))
        if match_exact and "--comparison" not in opts:
            raise UsageError("--match-exact exige --comparison")
        verify_ab(opts["--model-a"], opts["--factor-a"], opts["--bundle-a"],
                  opts["--model-b"], opts["--factor-b"], opts["--bundle-b"],
                  result_a_path=opts.get("--result-a"), result_b_path=opts.get("--result-b"),
                  extract_a_path=opts.get("--extract-a"), extract_b_path=opts.get("--extract-b"),
                  comparison_path=opts.get("--comparison"),
                  match_exact=match_exact,
                  check_mechanics=bool(opts.get("--check-mechanics", False)))
        return
    raise UsageError(
        f"commande inconnue : {command!r} "
        "(attendu : import, export, validate, edit, solve, verify-bundle ou verify-ab)")


def _report(error):
    print(f"erreur : {error}", file=sys.stderr)
    for note in getattr(error, "__notes__", ()):
        print(f"note : {note}", file=sys.stderr)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        run(args)
    except UsageError as error:
        _report(error)
        return 2
    except EditorError as error:
        _report(error)
        return 1
    except KeyboardInterrupt as error:
        print("erreur : opération interrompue", file=sys.stderr)
        for note in getattr(error, "__notes__", ()):
            print(f"note : {note}", file=sys.stderr)
        return 130
    except Exception as error:  # noqa: BLE001
        print(
            f"erreur : échec inattendu ({type(error).__name__}) : {error}",
            file=sys.stderr)
        for note in getattr(error, "__notes__", ()):
            print(f"note : {note}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
