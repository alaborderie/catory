#!/usr/bin/env python3
"""Adaptateur ligne de commande de l'éditeur de modèle Catory.

Usage depuis la racine du dépôt :

    python3 ui/editor/run.py import MSH --unit m|mm --E PA --nu NU \
        --thickness M --model MODEL.json [--plane MODEL.txt] \
        [--hypothesis plane_stress|plane_strain|axisymmetric]
    python3 ui/editor/run.py export MODEL.json MODEL.txt
    python3 ui/editor/run.py validate MODEL.json [--check-conformity] [--svg OUT.svg]
    python3 ui/editor/run.py vtu MODEL.json --out OUT.vtu [--result RESULT.txt]
    python3 ui/editor/run.py quality MODEL.json [--json] [--min-angle ...] \
        [--max-angle ...] [--max-aspect ...] [--min-mean-ratio ...] \
        [--min-jacobian ...]
    python3 ui/editor/run.py modal MODEL.json --density RHO [--modes N] \
        [--mass consistent|lumped] [--json] [--vtu OUT.vtu]
    python3 ui/editor/run.py buckling MODEL.json [--modes N] [--json] \
        [--vtu OUT.vtu]
    python3 ui/editor/run.py transient MODEL.json --density RHO --dt DT \
        --steps N [--mass consistent|lumped] [--alpha A] [--beta B] \
        [--json] [--pvd OUT.pvd]
    python3 ui/editor/run.py harmonic MODEL.json --density RHO \
        --freq F1,F2,... | --fmin FMIN --fmax FMAX --nfreq N \
        [--rayleigh-alpha A] [--rayleigh-beta B] \
        [--structural-damping ETA] [--mass consistent|lumped] [--json]
    python3 ui/editor/run.py stress MODEL.json --result RESULT.txt|json [--json]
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

import json
import math
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    DEFAULT_HYPOTHESIS,
    EditorError, EditorModel, OutputError, check_mesh_quality, edit_command,
    import_gmsh, length_scale, require_interface_conformity,
    run_buckling_analysis, run_harmonic_analysis, run_modal_analysis,
    run_stress_analysis, run_transient_analysis,
    write_conformity_svg, write_vtu,
)
from ui.editor.analysis import build_analysis_mesh  # noqa: E402
from ui.editor.model import (  # noqa: E402
    _atomic_write_many, _loads_strict_json, _number_text,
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


def _quad_quality_text(report):
    lines = [
        f"Qualité géométrique Q4 : {report.quad_count} quadrangles",
        f"aires : min {report.min_area_m2:.6g} m², "
        f"max {report.max_area_m2:.6g} m², "
        f"rapport {report.area_ratio:.6g}",
        f"angles : min {report.min_angle_deg:.6g}°, "
        f"max {report.max_angle_deg:.6g}°",
        f"aspect ratio max : {report.max_aspect_ratio:.6g}",
        f"jacobian ratio : min {report.min_jacobian_ratio:.6g}, "
        f"médiane {report.median_jacobian_ratio:.6g}",
        f"quadrangles signalés : {len(report.flagged_quads)}",
    ]
    for quad in report.flagged_quads:
        lines.append(
            f"  quadrangle {quad.quad_id} : "
            f"aire {quad.area_m2:.6g} m², "
            f"arêtes {quad.min_edge_m:.6g}..{quad.max_edge_m:.6g} m, "
            f"angles {quad.min_angle_deg:.6g}..{quad.max_angle_deg:.6g}°, "
            f"aspect {quad.aspect_ratio:.6g}, "
            f"jacobian ratio {quad.jacobian_ratio:.6g}")
    return "\n".join(lines)


def _quality_text(report):
    lines = [
        f"Qualité géométrique T3 : {report.triangle_count} triangles",
        f"aires : min {report.min_area_m2:.6g} m², "
        f"max {report.max_area_m2:.6g} m², "
        f"rapport {report.area_ratio:.6g}",
        f"angles : min {report.min_angle_deg:.6g}°, "
        f"max {report.max_angle_deg:.6g}°",
        f"aspect ratio max : {report.max_aspect_ratio:.6g}",
        f"mean ratio : min {report.min_mean_ratio:.6g}, "
        f"médiane {report.median_mean_ratio:.6g}",
        f"triangles signalés : {len(report.flagged_triangles)}",
    ]
    for triangle in report.flagged_triangles:
        lines.append(
            f"  triangle {triangle.triangle_id} : "
            f"aire {triangle.area_m2:.6g} m², "
            f"arêtes {triangle.min_edge_m:.6g}..{triangle.max_edge_m:.6g} m, "
            f"angles {triangle.min_angle_deg:.6g}.."
            f"{triangle.max_angle_deg:.6g}°, "
            f"aspect {triangle.aspect_ratio:.6g}, "
            f"mean ratio {triangle.mean_ratio:.6g}")
    return "\n".join(lines)


def _quality_command(args):
    if not args or not args[0] or args[0].startswith("--"):
        raise UsageError(
            "usage attendu : quality MODEL.json [--json] [--min-angle ...] "
            "[--max-angle ...] [--max-aspect ...] [--min-mean-ratio ...] "
            "[--min-jacobian ...]")
    model_path = args[0]
    opts = _options(
        args[1:], (),
        ("--min-angle", "--max-angle", "--max-aspect", "--min-mean-ratio",
         "--min-jacobian"),
        flags=("--json",))
    thresholds = {}
    if "--min-angle" in opts:
        thresholds["min_angle_deg"] = _parse_number(
            opts["--min-angle"], "--min-angle")
    if "--max-angle" in opts:
        thresholds["max_angle_deg"] = _parse_number(
            opts["--max-angle"], "--max-angle")
    if "--max-aspect" in opts:
        thresholds["max_aspect_ratio"] = _parse_number(
            opts["--max-aspect"], "--max-aspect")
    if "--min-mean-ratio" in opts:
        thresholds["min_mean_ratio"] = _parse_number(
            opts["--min-mean-ratio"], "--min-mean-ratio")
    if "--min-jacobian" in opts:
        thresholds["min_jacobian_ratio"] = _parse_number(
            opts["--min-jacobian"], "--min-jacobian")
    model = EditorModel.load(model_path)
    report = check_mesh_quality(model, **thresholds)
    if opts.get("--json"):
        print(json.dumps(
            report.to_dict(), ensure_ascii=False, allow_nan=False, indent=2,
            sort_keys=True))
    else:
        print(_quad_quality_text(report) if model.quads
              else _quality_text(report))


def _parse_modes(text, label="--modes"):
    token = text
    digits = token[1:] if token.startswith("+") else token
    if (not digits or not digits.isascii() or not digits.isdigit()):
        raise UsageError(f"{label} : entier strictement positif attendu")
    try:
        value = int(digits)
    except ValueError:
        raise UsageError(f"{label} : entier strictement positif attendu") from None
    if value < 1:
        raise UsageError(f"{label} doit être supérieur ou égal à 1")
    return value


def _check_analysis_vtu_target(output_path, model_path):
    target = Path(output_path)
    raw = os.fspath(output_path)
    if not raw or not target.name or raw.endswith(os.sep):
        raise OutputError(f"chemin de sortie VTU invalide : {raw!r}")
    try:
        if target.is_symlink() or any(
                parent.is_symlink() for parent in target.parents):
            raise OutputError(
                "la sortie VTU ne peut pas être un lien symbolique ni "
                f"traverser un lien symbolique : {output_path}")
        if target.exists() and target.is_dir():
            raise OutputError(f"la cible VTU est un répertoire : {target}")
    except OutputError:
        raise
    except OSError as error:
        raise OutputError(
            f"chemin de sortie VTU inaccessible : {error}") from None
    _refuse_collisions([
        ("modèle source", model_path),
        ("sortie VTU", output_path),
    ])
    if _same_target(output_path, "/tmp/catory-heavy.lock"):
        raise OutputError(
            "collision de chemins : la sortie VTU "
            f"{str(output_path)!r} désigne le verrou partagé")


def _write_analysis_vtu(result, mesh, output_path, model_path):
    _check_analysis_vtu_target(output_path, model_path)
    try:
        result.write_vtu(mesh, output_path)
    except Exception as error:  # noqa: BLE001
        raise OutputError(f"écriture VTU impossible : {error}") from None


def _check_transient_pvd_target(output_path, model_path):
    target = Path(output_path)
    raw = os.fspath(output_path)
    if (not raw or not target.name or raw.endswith(os.sep)
            or target.name in (".", "..")):
        raise OutputError(f"chemin de sortie PVD invalide : {raw!r}")
    try:
        if target.is_symlink() or any(
                parent.is_symlink() for parent in target.parents):
            raise OutputError(
                "la sortie PVD ne peut pas être un lien symbolique ni "
                f"traverser un lien symbolique : {output_path}")
        if target.exists() and target.is_dir():
            raise OutputError(f"la cible PVD est un répertoire : {target}")
        parent = target.parent
        if not parent.exists() or not parent.is_dir():
            raise OutputError(
                f"le répertoire parent de la sortie PVD est absent : {parent}")
    except OutputError:
        raise
    except OSError as error:
        raise OutputError(
            f"chemin de sortie PVD inaccessible : {error}") from None
    _refuse_collisions([
        ("modèle source", model_path),
        ("sortie PVD", output_path),
    ])
    lock = Path("/tmp/catory-heavy.lock")
    if _same_target(output_path, lock):
        raise OutputError(
            "collision de chemins : la sortie PVD "
            f"{str(output_path)!r} désigne le verrou partagé")
    try:
        resolved_target = target.resolve(strict=False)
        resolved_lock = lock.resolve(strict=False)
    except (OSError, RuntimeError):
        resolved_target = resolved_lock = None
    if resolved_target is not None and (
            resolved_target == resolved_lock
            or resolved_lock in resolved_target.parents):
        raise OutputError(
            "collision de chemins : la sortie PVD "
            f"{str(output_path)!r} désigne le verrou partagé")


def _write_transient_pvd(result, mesh, output_path, model_path):
    # Revalider juste avant l'écriture pour couvrir un lien ou une collision
    # créé pendant la résolution ; l'exporteur revérifie aussi avant de publier.
    _check_transient_pvd_target(output_path, model_path)
    try:
        result.write_pvd(mesh, output_path)
    except Exception as error:  # noqa: BLE001
        raise OutputError(f"écriture PVD impossible : {error}") from None


def _modal_text(result):
    lines = [
        "Analyse modale 2D :",
        f"nœuds : {result.n_nodes}, éléments : {result.n_elements}, "
        f"DDL libres : {result.n_free_dofs}",
        "hypothèse : "
        + ("déformations planes" if result.plane_strain
           else "contraintes planes"),
        f"masse : {result.mass_formulation}, "
        f"masse totale : {result.total_mass_kg:.12g} kg",
        f"modes : {len(result.modes)}",
    ]
    for mode in result.modes:
        lines.append(
            f"  mode {mode.mode_index} : fréquence "
            f"{mode.frequency_hz:.12g} Hz, pulsation "
            f"{mode.omega_rad_s:.12g} rad/s, résidu relatif "
            f"{mode.relative_residual:.3g}")
    return "\n".join(lines)


def _buckling_text(result):
    lines = [
        "Analyse de flambement linéaire 2D :",
        f"nœuds : {result.n_nodes}, éléments : {result.n_elements}, "
        f"DDL libres : {result.n_free_dofs}",
        "hypothèse : "
        + ("déformations planes" if result.plane_strain
           else "contraintes planes"),
        f"modes : {len(result.modes)}",
    ]
    for mode in result.modes:
        lines.append(
            f"  mode {mode.mode_index} : facteur de charge critique "
            f"{mode.load_factor:.12g}, déplacement max "
            f"{mode.max_displacement_m:.12g} m, résidu relatif "
            f"{mode.relative_residual:.3g}")
    return "\n".join(lines)


def _transient_text(result):
    steps = result.steps
    last = steps[-1]
    max_residual = max(step.relative_residual for step in steps)
    lines = [
        "Analyse dynamique transitoire 2D (Newmark-β) :",
        f"nœuds : {result.n_nodes}, éléments : {result.n_elements}, "
        f"DDL libres : {result.n_free_dofs}",
        "hypothèse : "
        + ("déformations planes" if result.plane_strain
           else "contraintes planes"),
        f"masse : {result.mass_formulation}, "
        f"masse totale : {result.total_mass_kg:.12g} kg",
        f"amortissement de Rayleigh : alpha "
        f"{result.rayleigh_alpha:.12g}, bêta {result.rayleigh_beta:.12g}",
        f"pas : {len(steps)} (pas 0 à {last.step}), "
        f"pas de temps : {result.dt_s:.12g} s",
        f"temps final : {last.time_s:.12g} s",
        f"déplacement max : {last.max_displacement_m:.12g} m",
        f"énergie cinétique : {last.kinetic_energy_J:.12g} J",
        f"énergie de déformation : {last.strain_energy_J:.12g} J",
        f"énergie totale : {last.total_energy_J:.12g} J",
        f"résidu max (relatif) : {max_residual:.3g}",
    ]
    return "\n".join(lines)


def _transient_steps(text):
    token = text
    digits = token[1:] if token[:1] in ("+", "-") else token
    if not digits or not digits.isascii() or not digits.isdigit():
        raise UsageError("--steps : entier attendu")
    try:
        return int(token)
    except ValueError:
        # Chaîne entière démesurée : laisser l'analyse refuser la plage.
        return -1000000 if token.startswith("-") else 1000000


def _transient_command(args):
    if not args or not args[0] or args[0].startswith("--"):
        raise UsageError(
            "usage attendu : transient MODEL.json --density RHO --dt DT "
            "--steps N [--mass consistent|lumped] [--alpha A] [--beta B] "
            "[--json] [--pvd OUT.pvd]")
    model_path = args[0]
    opts = _options(
        args[1:], ("--density", "--dt", "--steps"),
        ("--mass", "--alpha", "--beta", "--pvd"),
        flags=("--json",))
    density = _parse_number(opts["--density"], "--density")
    dt = _parse_number(opts["--dt"], "--dt")
    steps = _transient_steps(opts["--steps"])
    mass = opts.get("--mass", "consistent")
    if mass not in ("consistent", "lumped"):
        raise UsageError("--mass attendu : consistent ou lumped")
    alpha = (_parse_number(opts["--alpha"], "--alpha")
             if "--alpha" in opts else 0.0)
    beta = (_parse_number(opts["--beta"], "--beta")
            if "--beta" in opts else 0.0)
    pvd_path = opts.get("--pvd")
    if pvd_path is not None:
        _check_transient_pvd_target(pvd_path, model_path)
    model = EditorModel.load(model_path)
    result = run_transient_analysis(
        model, density_kg_m3=density, dt_s=dt, n_steps=steps,
        mass_formulation=mass, rayleigh_alpha=alpha, rayleigh_beta=beta)
    if pvd_path is not None:
        mesh = build_analysis_mesh(model)
        _write_transient_pvd(result, mesh, pvd_path, model_path)
    if opts.get("--json"):
        print(json.dumps(
            result.to_dict(), ensure_ascii=False, allow_nan=False, indent=2,
            sort_keys=True))
    else:
        print(_transient_text(result))


def _modal_command(args):
    if not args or not args[0] or args[0].startswith("--"):
        raise UsageError(
            "usage attendu : modal MODEL.json --density RHO [--modes N] "
            "[--mass consistent|lumped] [--json] [--vtu OUT.vtu]")
    model_path = args[0]
    opts = _options(
        args[1:], ("--density",), ("--modes", "--mass", "--vtu"),
        flags=("--json",))
    density = _parse_number(opts["--density"], "--density")
    modes = (_parse_modes(opts["--modes"])
             if "--modes" in opts else 4)
    mass = opts.get("--mass", "consistent")
    if mass not in ("consistent", "lumped"):
        raise UsageError("--mass attendu : consistent ou lumped")
    vtu_path = opts.get("--vtu")
    if vtu_path is not None:
        _check_analysis_vtu_target(vtu_path, model_path)
    model = EditorModel.load(model_path)
    result = run_modal_analysis(
        model, density_kg_m3=density, n_modes=modes,
        mass_formulation=mass)
    if vtu_path is not None:
        mesh = build_analysis_mesh(model)
        _write_analysis_vtu(result, mesh, vtu_path, model_path)
    if opts.get("--json"):
        print(json.dumps(
            result.to_dict(), ensure_ascii=False, allow_nan=False, indent=2,
            sort_keys=True))
    else:
        print(_modal_text(result))


def _buckling_command(args):
    if not args or not args[0] or args[0].startswith("--"):
        raise UsageError(
            "usage attendu : buckling MODEL.json [--modes N] [--json] "
            "[--vtu OUT.vtu]")
    model_path = args[0]
    opts = _options(
        args[1:], (), ("--modes", "--vtu"), flags=("--json",))
    modes = (_parse_modes(opts["--modes"])
             if "--modes" in opts else 4)
    vtu_path = opts.get("--vtu")
    if vtu_path is not None:
        _check_analysis_vtu_target(vtu_path, model_path)
    model = EditorModel.load(model_path)
    result = run_buckling_analysis(model, n_modes=modes)
    if vtu_path is not None:
        mesh = build_analysis_mesh(model)
        _write_analysis_vtu(result, mesh, vtu_path, model_path)
    if opts.get("--json"):
        print(json.dumps(
            result.to_dict(), ensure_ascii=False, allow_nan=False, indent=2,
            sort_keys=True))
    else:
        print(_buckling_text(result))


def _frequency_values(opts):
    has_freq = "--freq" in opts
    range_keys = [
        key for key in ("--fmin", "--fmax", "--nfreq") if key in opts]
    if has_freq and range_keys:
        raise UsageError(
            "--freq est incompatible avec --fmin/--fmax/--nfreq")
    if has_freq:
        text = opts["--freq"]
        if not isinstance(text, str) or not text:
            raise UsageError("--freq : liste de fréquences attendue")
        tokens = text.split(",")
        if any(not token.strip() for token in tokens):
            raise UsageError("--freq : liste de fréquences invalide")
        values = [_parse_number(token.strip(), "--freq")
                  for token in tokens]
        if len(values) > 500:
            raise UsageError("--freq : au plus 500 fréquences attendues")
        return values
    if not range_keys:
        raise UsageError(
            "--freq ou --fmin/--fmax/--nfreq sont obligatoires")
    if len(range_keys) != 3:
        missing = next(
            key for key in ("--fmin", "--fmax", "--nfreq")
            if key not in opts)
        raise UsageError(f"option obligatoire manquante : {missing}")
    minimum = _parse_number(opts["--fmin"], "--fmin")
    maximum = _parse_number(opts["--fmax"], "--fmax")
    count = _parse_modes(opts["--nfreq"], "--nfreq")
    if count > 500:
        raise UsageError("--nfreq doit être inférieur ou égal à 500")
    if maximum < minimum:
        raise UsageError("--fmax doit être supérieur ou égal à --fmin")
    if count == 1:
        return [minimum]
    step = (maximum - minimum) / (count - 1)
    values = [minimum + step * index for index in range(count)]
    values[-1] = maximum
    if not all(math.isfinite(value) for value in values):
        raise UsageError("plage fréquentielle hors plage f64")
    return values


def _harmonic_text(result):
    # L'hypothèse n'est pas stockée dans HarmonicResult : message neutre.
    lines = [
        "Analyse harmonique 2D :",
        f"nœuds : {result.n_nodes}, éléments : {result.n_elements}, "
        f"DDL libres : {result.n_free_dofs}",
        f"masse : {result.mass_formulation}, "
        f"masse totale : {result.total_mass_kg:.12g} kg",
        f"amortissement : Rayleigh alpha {result.rayleigh_alpha:.12g}, "
        f"bêta {result.rayleigh_beta:.12g}, structurel "
        f"{result.structural_damping:.12g}",
        f"fréquences : {len(result.steps)}",
    ]
    for step in result.steps:
        lines.append(
            f"  fréquence {step.frequency_Hz:.12g} Hz : amplitude max "
            f"{step.max_amplitude_m:.12g} m, résidu relatif "
            f"{step.relative_residual:.3g}")
    peak = max(result.steps, key=lambda step: step.max_amplitude_m)
    max_residual = max(step.relative_residual for step in result.steps)
    lines.append(
        f"pic d'amplitude : {peak.max_amplitude_m:.12g} m à "
        f"{peak.frequency_Hz:.12g} Hz")
    lines.append(f"résidu max (relatif) : {max_residual:.3g}")
    return "\n".join(lines)


def _stress_hypothesis_label(hypothesis):
    if hypothesis == "plane_strain":
        return "déformations planes"
    if hypothesis == "axisymmetric":
        return "axisymétrique"
    return "contraintes planes"


def _stress_text(report):
    lines = [
        "Post-traitement des contraintes :",
        f"hypothèse : {_stress_hypothesis_label(report.hypothesis)}",
        f"nœuds : {report.n_nodes}, éléments : {report.n_elements}",
        f"von Mises max : {report.max_von_mises_Pa:.12g} Pa",
        f"Tresca max : {report.max_tresca_Pa:.12g} Pa",
        f"σ1 max : {report.max_principal_Pa:.12g} Pa",
        f"σ3 min : {report.min_principal_Pa:.12g} Pa",
        f"élément critique : {report.critical_element_id} "
        f"(indice {report.critical_element_index}, von Mises "
        f"{report.elements[report.critical_element_index].von_mises_Pa:.12g} "
        "Pa)",
    ]
    return "\n".join(lines)


def _harmonic_command(args):
    if not args or not args[0] or args[0].startswith("--"):
        raise UsageError(
            "usage attendu : harmonic MODEL.json --density RHO "
            "--freq F1,F2,... | --fmin FMIN --fmax FMAX --nfreq N "
            "[--rayleigh-alpha A] [--rayleigh-beta B] "
            "[--structural-damping ETA] [--mass consistent|lumped] [--json]")
    model_path = args[0]
    opts = _options(
        args[1:], ("--density",),
        ("--freq", "--fmin", "--fmax", "--nfreq", "--rayleigh-alpha",
         "--rayleigh-beta", "--structural-damping", "--mass"),
        flags=("--json",))
    density = _parse_number(opts["--density"], "--density")
    frequencies = _frequency_values(opts)
    mass = opts.get("--mass", "consistent")
    if mass not in ("consistent", "lumped"):
        raise UsageError("--mass attendu : consistent ou lumped")
    alpha = (_parse_number(opts["--rayleigh-alpha"], "--rayleigh-alpha")
             if "--rayleigh-alpha" in opts else 0.0)
    beta = (_parse_number(opts["--rayleigh-beta"], "--rayleigh-beta")
            if "--rayleigh-beta" in opts else 0.0)
    eta = (_parse_number(
        opts["--structural-damping"], "--structural-damping")
        if "--structural-damping" in opts else 0.0)
    model = EditorModel.load(model_path)
    result = run_harmonic_analysis(
        model, frequencies_Hz=frequencies, density_kg_m3=density,
        rayleigh_alpha=alpha, rayleigh_beta=beta,
        structural_damping=eta, mass_formulation=mass)
    if opts.get("--json"):
        print(json.dumps(
            result.to_dict(), ensure_ascii=False, allow_nan=False, indent=2,
            sort_keys=True))
    else:
        print(_harmonic_text(result))


def _stress_result(model, result_path):
    import stat

    target = Path(result_path)
    if target.is_symlink() or any(
            parent.is_symlink() for parent in target.parents):
        raise EditorError(
            f"refus de lire un résultat via un lien symbolique : "
            f"{result_path}")
    try:
        info = os.lstat(target)
    except OSError as error:
        raise EditorError(
            f"impossible de lire le résultat {result_path} : {error}"
        ) from None
    if not stat.S_ISREG(info.st_mode):
        raise EditorError(
            f"refus de lire un fichier résultat non régulier : {result_path}")
    try:
        raw = target.read_bytes()
    except OSError as error:
        raise EditorError(
            f"impossible de lire le résultat {result_path} : {error}"
        ) from None
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        text = None
    if text is not None and text.startswith("CATORY-EDITOR-RESULT"):
        from ui.editor.provenance import parse_result
        return parse_result(text, model)
    try:
        json_text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise EditorError(
            f"résultat non lisible (ni texte ASCII ni JSON UTF-8) : "
            f"{result_path}") from None
    return _loads_strict_json(json_text)


def _stress_command(args):
    if not args or not args[0] or args[0].startswith("--"):
        raise UsageError(
            "usage attendu : stress MODEL.json --result RESULT.txt|json "
            "[--json]")
    model_path = args[0]
    opts = _options(
        args[1:], ("--result",), (), flags=("--json",))
    model = EditorModel.load(model_path)
    result = _stress_result(model, opts["--result"])
    report = run_stress_analysis(model, result)
    if opts.get("--json"):
        print(json.dumps(
            report.to_dict(), ensure_ascii=False, allow_nan=False, indent=2,
            sort_keys=True))
    else:
        print(_stress_text(report))


def run(argv):
    if not argv:
        raise UsageError("commande manquante (import, export, validate, quality, "
                         "edit, vtu, modal, buckling, transient, harmonic, "
                         "stress, solve, verify-bundle ou verify-ab)")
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
            _raise_if_issues(issues, "Q4" if model.quads else "T3")
        return
    if command == "quality":
        _quality_command(argv[1:])
        return
    if command == "modal":
        _modal_command(argv[1:])
        return
    if command == "buckling":
        _buckling_command(argv[1:])
        return
    if command == "transient":
        _transient_command(argv[1:])
        return
    if command == "harmonic":
        _harmonic_command(argv[1:])
        return
    if command == "stress":
        _stress_command(argv[1:])
        return
    if command == "edit":
        if len(argv) < 2 or not argv[1] or argv[1].startswith("--"):
            raise UsageError(
                "usage attendu : edit MODEL.json --ops OPS.json --out OUT.json [--plane OUT.txt]")
        opts = _options(argv[2:], ("--ops", "--out"), ("--plane",))
        edit_command(argv[1], opts["--ops"], opts["--out"],
                     plane_path=opts.get("--plane"))
        return
    if command == "vtu":
        if not argv[1:] or not argv[1] or argv[1].startswith("--"):
            raise UsageError(
                "usage attendu : vtu MODEL.json --out OUT.vtu [--result RESULT.txt]")
        opts = _options(argv[2:], ("--out",), ("--result",))
        model_path = argv[1]
        output_path = opts["--out"]
        result_path = opts.get("--result")
        collisions = [("modèle source", model_path),
                      ("sortie VTU", output_path)]
        if result_path is not None:
            collisions.append(("résultat source", result_path))
        _refuse_collisions(collisions)
        model = EditorModel.load(model_path)
        result = None
        if result_path is not None:
            from ui.editor.provenance import parse_result
            from ui.editor.vtu import VtuError
            try:
                raw = Path(result_path).read_bytes()
            except OSError as error:
                raise VtuError(
                    f"impossible de lire le résultat {result_path} : {error}") from None
            try:
                text = raw.decode("ascii")
            except UnicodeDecodeError:
                raise VtuError(
                    f"résultat non ASCII : {result_path}") from None
            result = parse_result(text, model)
        protected = [model_path]
        if result_path is not None:
            protected.append(result_path)
        write_vtu(model, output_path, result=result,
                  protected_paths=tuple(protected))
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
        "(attendu : import, export, validate, quality, edit, vtu, modal, "
        "buckling, transient, harmonic, stress, solve, verify-bundle ou "
        "verify-ab)")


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
