#!/usr/bin/env python3
"""Comparaison reproductible de deux calculs Catory réels (A et B).

Usage depuis la racine du dépôt :

    python3 ui/compare/run.py ID A_UM B_UM OUTPUT_DIR

Exécute deux vrais calculs Blood `plane` d'un même exemple via `ui.solver`
(qui prend lui-même `/tmp/catory-heavy.lock`, sans double prise) et exporte
`a.txt` et `b.txt` au format `CATORY 1` via `ui.bridge.run`, puis écrit
`comparison.csv` et `manifest.json` dans un répertoire `OUTPUT_DIR` neuf sans
jamais écraser une cible existante ni laisser de résultat partiel.
"""

import csv
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui import examples, solver  # noqa: E402
from ui.bridge import run as bridge  # noqa: E402

import catory  # noqa: E402  (path prepared by ui.examples)
from catory import engine as catory_engine  # noqa: E402

SCHEMA_VERSION = 1
FORMAT_NAME = "catory-compare-1"
HEAVY_TIMEOUT_S = solver.HEAVY_TIMEOUT_S
MAX_OUTPUT_BYTES = bridge.MAX_OUTPUT_BYTES
MATCH_EPSILON = 2.220446049250313e-16
MATCH_TOLERANCE_ULPS = 8.0

STATUS_MATCHED = "matched"
STATUS_OUT_OF_RANGE = "out_of_b_range"

CSV_COLUMNS = (
    "a_frame_index",
    "a_displacement_um",
    "a_force_n",
    "status",
    "b_frame_index",
    "b_displacement_um",
    "b_force_n",
    "delta_displacement_um",
    "delta_force_n",
    "delta_ux_min_um",
    "delta_ux_max_um",
    "delta_ux_max_abs_signed_um",
    "delta_ux_max_abs_node",
    "delta_uy_min_um",
    "delta_uy_max_um",
    "delta_uy_max_abs_signed_um",
    "delta_uy_max_abs_node",
    "delta_u_norm_max_um",
    "delta_damage_min",
    "delta_damage_max",
    "delta_damage_max_abs_signed",
    "delta_damage_max_abs_node",
)

OUTPUT_FILES = ("a.txt", "b.txt", "comparison.csv", "manifest.json")


class CompareError(Exception):
    """Erreur signalée en français sur stderr, avec un code non nul."""


class UsageError(CompareError):
    """Arguments de ligne de commande invalides."""


class InputError(CompareError):
    """Identifiant, charges ou chemin de sortie invalides."""


class ResultError(CompareError):
    """Résultat ou géométrie non conforme au contrat."""


class OutputError(CompareError):
    """Écriture impossible, cible déjà existante ou taille dépassée."""


def _norm_zero(value):
    return 0.0 if value == 0.0 else value


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResultError(f"{label} doit être un nombre")
    number = float(value)
    if not math.isfinite(number):
        raise ResultError(f"{label} doit être un nombre fini")
    return _norm_zero(number)


def _sha256_file(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _parse_load(text, label):
    try:
        return bridge.parse_load(text)
    except bridge.InputError as error:
        message = str(error).replace("LOAD_UM", label)
        raise InputError(message) from None


def _validate_output_dir(output_dir):
    if not isinstance(output_dir, (str, os.PathLike)):
        raise OutputError("OUTPUT_DIR invalide")
    raw = os.fspath(output_dir)
    if not raw or not raw.strip():
        raise OutputError("OUTPUT_DIR vide")
    path = Path(raw)
    if path.name in ("", ".", "..") or path == path.parent:
        raise OutputError(f"OUTPUT_DIR invalide : {raw!r}")
    if os.path.lexists(path):
        raise OutputError(
            f"OUTPUT_DIR existe déjà (aucun écrasement autorisé) : {raw}")
    parent = path.parent
    if os.path.lexists(parent) and not parent.is_dir():
        raise OutputError(
            f"le parent de OUTPUT_DIR n'est pas un répertoire : {parent}")
    return path


def validate_inputs(example_id, a_text, b_text, output_dir):
    """Valide ID, A_UM, B_UM et OUTPUT_DIR avant tout calcul lourd."""
    try:
        internal_id = bridge.resolve_example(example_id)
    except bridge.InputError as error:
        raise InputError(str(error)) from None
    a_um = _parse_load(a_text, "A_UM")
    b_um = _parse_load(b_text, "B_UM")
    for label, value in (("A_UM", a_um), ("B_UM", b_um)):
        try:
            examples.check_load(internal_id, value)
        except ValueError as error:
            raise InputError(f"{label} : {error}") from None
    out_path = _validate_output_dir(output_dir)
    return internal_id, a_um, b_um, out_path


def _display_binary_path(resolved_path):
    try:
        rel = resolved_path.resolve().relative_to(REPO_ROOT.resolve())
        return rel.as_posix()
    except ValueError:
        return f"<external>/{resolved_path.name}"


def resolve_binary_info(binary=None):
    """Résout le binaire Blood `plane` et calcule son empreinte SHA-256."""
    if binary is not None:
        origin = "binary_argument"
    elif os.environ.get("CATORY_PLANE"):
        origin = "CATORY_PLANE"
    elif os.environ.get("CATORY_HOME"):
        origin = "CATORY_HOME"
    else:
        origin = "source_tree"
    try:
        resolved = catory_engine.find_binary("plane", binary)
    except catory.BinaryNotFoundError as error:
        raise CompareError(
            "solveur Blood plane introuvable ou inexécutable") from error
    try:
        digest, size = _sha256_file(resolved)
    except OSError as error:
        raise CompareError(
            f"impossible de lire le binaire Blood plane : {error}") from error
    return {
        "name": "plane",
        "origin": origin,
        "path": _display_binary_path(resolved),
        "sha256": digest,
        "bytes": size,
    }


def _model_parameters(example_id, node_count, cell_count):
    spec = examples.definition(example_id)
    base = {
        "id": example_id,
        "title": spec["title"],
        "min_um": spec["min_um"],
        "max_um": spec["max_um"],
        "plane_stress": True,
        "steps": list(examples.STEPS),
        "node_count": node_count,
        "cell_count": cell_count,
    }
    if example_id == examples.ELASTIC_ID:
        base.update({
            "length_m": examples.ELASTIC_LENGTH,
            "height_m": examples.ELASTIC_HEIGHT,
            "thickness_m": examples.ELASTIC_THICKNESS,
            "nx": examples.ELASTIC_NX,
            "ny": examples.ELASTIC_NY,
            "young_pa": examples.ELASTIC_YOUNG,
            "poisson": examples.ELASTIC_POISSON,
            "at2": None,
        })
    elif example_id == examples.DAMAGE_ID:
        gc, length, eta = examples.DAMAGE_LAW
        base.update({
            "length_m": examples.DAMAGE_LENGTH,
            "height_m": examples.DAMAGE_HEIGHT,
            "thickness_m": examples.DAMAGE_THICKNESS,
            "nx": examples.DAMAGE_NX,
            "ny": examples.DAMAGE_NY,
            "young_pa": examples.DAMAGE_YOUNG,
            "poisson": examples.DAMAGE_POISSON,
            "at2": {
                "gc_j_m2": gc,
                "internal_length_m": length,
                "residual_eta": eta,
            },
        })
    else:
        raise InputError(f"exemple inconnu : {example_id!r}")
    return base


def match_tolerance_um(a_displacement_um, b_displacements):
    """Tolérance absolue en µm de la convention commune (8 * eps * max(1, |uA|, max|uB|))."""
    scale = max(
        1.0,
        abs(a_displacement_um),
        max(abs(val) for val in b_displacements),
    )
    return MATCH_TOLERANCE_ULPS * MATCH_EPSILON * scale


def match_step(a_displacement_um, b_displacements):
    """Associe un pas A au pas B le plus proche en déplacement imposé.

    Convention commune (marge absolue = 8 * 2.220446049250313e-16 * max(1, |uA|, max|uB|)) :
    - hors plage calculée de B seulement au-delà de cette marge ;
    - égalité si distance <= minimum + marge : plus petit déplacement imposé
      de B, puis premier indice de frame de B ;
    - les valeurs brutes sont conservées pour les écarts.
    """
    if not b_displacements:
        raise ResultError("aucune frame disponible dans B")
    target = _finite(a_displacement_um, "a_displacement_um")
    clean_b = [
        _finite(val, f"b_displacement_um[{idx}]")
        for idx, val in enumerate(b_displacements)
    ]
    tol = match_tolerance_um(target, clean_b)
    b_min = min(clean_b)
    b_max = max(clean_b)
    if target < b_min - tol or target > b_max + tol:
        return None
    distances = [abs(value - target) for value in clean_b]
    min_dist = min(distances)
    candidates = [
        (clean_b[index], index)
        for index, dist in enumerate(distances)
        if dist <= min_dist + tol
    ]
    return min(candidates)[1]


def _signed_field_stats(values_a, values_b, label):
    """Retourne (min, max, signed_max_abs, node_index) pour B - A."""
    if len(values_a) != len(values_b) or not values_a:
        raise ResultError(f"{label} : tailles nodales incompatibles")
    deltas = [
        _finite(b_val - a_val, f"{label}[{idx}]")
        for idx, (a_val, b_val) in enumerate(zip(values_a, values_b))
    ]
    min_val = min(deltas)
    max_val = max(deltas)
    peak_idx = 0
    peak_val = deltas[0]
    peak_abs = abs(peak_val)
    for idx in range(1, len(deltas)):
        cur = deltas[idx]
        cur_abs = abs(cur)
        if cur_abs > peak_abs:
            peak_abs = cur_abs
            peak_val = cur
            peak_idx = idx
    return min_val, max_val, peak_val, peak_idx


def _extract_frames(example_id, result, node_count, run_label):
    try:
        return bridge._validate_result(example_id, result, node_count)
    except bridge.ResultError as error:
        raise ResultError(f"calcul {run_label} invalide : {error}") from None


def compare_results(example_id, result_a, result_b):
    """Compare deux résultats validés A et B d'un même exemple.

    Retourne `(rows, summary, geometry_counts)`.
    """
    try:
        nodes, cells = bridge._validate_geometry(example_id)
    except bridge.ResultError as error:
        raise ResultError(str(error)) from None
    node_count = len(nodes)
    cell_count = len(cells)
    frames_a = _extract_frames(example_id, result_a, node_count, "A")
    frames_b = _extract_frames(example_id, result_b, node_count, "B")

    b_displacements = [frame[0] for frame in frames_b]
    b_min = min(b_displacements)
    b_max = max(b_displacements)
    has_damage = example_id == examples.DAMAGE_ID

    rows = []
    matched_count = 0
    unavailable_count = 0

    for a_idx, (a_disp, a_force, a_u, a_dmg) in enumerate(frames_a):
        b_idx = match_step(a_disp, b_displacements)
        if b_idx is None:
            unavailable_count += 1
            rows.append({
                "a_frame_index": a_idx,
                "a_displacement_um": _norm_zero(a_disp),
                "a_force_n": _norm_zero(a_force),
                "status": STATUS_OUT_OF_RANGE,
                "b_frame_index": None,
                "b_displacement_um": None,
                "b_force_n": None,
                "delta_displacement_um": None,
                "delta_force_n": None,
                "delta_ux_min_um": None,
                "delta_ux_max_um": None,
                "delta_ux_max_abs_signed_um": None,
                "delta_ux_max_abs_node": None,
                "delta_uy_min_um": None,
                "delta_uy_max_um": None,
                "delta_uy_max_abs_signed_um": None,
                "delta_uy_max_abs_node": None,
                "delta_u_norm_max_um": None,
                "delta_damage_min": None,
                "delta_damage_max": None,
                "delta_damage_max_abs_signed": None,
                "delta_damage_max_abs_node": None,
            })
            continue

        matched_count += 1
        b_disp, b_force, b_u, b_dmg = frames_b[b_idx]
        delta_disp = _finite(b_disp - a_disp, "delta_displacement_um")
        delta_force = _finite(b_force - a_force, "delta_force_n")

        ux_a = [pair[0] for pair in a_u]
        ux_b = [pair[0] for pair in b_u]
        uy_a = [pair[1] for pair in a_u]
        uy_b = [pair[1] for pair in b_u]

        dux_min, dux_max, dux_peak, dux_node = _signed_field_stats(
            ux_a, ux_b, "delta_ux_um")
        duy_min, duy_max, duy_peak, duy_node = _signed_field_stats(
            uy_a, uy_b, "delta_uy_um")
        du_norm_max = _finite(
            max(
                math.hypot(bx - ax, by - ay)
                for (ax, ay), (bx, by) in zip(a_u, b_u)
            ),
            "delta_u_norm_max_um",
        )

        if has_damage:
            if a_dmg is None or b_dmg is None:
                raise ResultError("champ damage manquant sur un cas AT2")
            dd_min, dd_max, dd_peak, dd_node = _signed_field_stats(
                a_dmg, b_dmg, "delta_damage")
        else:
            if a_dmg is not None or b_dmg is not None:
                raise ResultError("champ damage inattendu sur un cas élastique")
            dd_min = dd_max = dd_peak = dd_node = None

        rows.append({
            "a_frame_index": a_idx,
            "a_displacement_um": _norm_zero(a_disp),
            "a_force_n": _norm_zero(a_force),
            "status": STATUS_MATCHED,
            "b_frame_index": b_idx,
            "b_displacement_um": _norm_zero(b_disp),
            "b_force_n": _norm_zero(b_force),
            "delta_displacement_um": delta_disp,
            "delta_force_n": delta_force,
            "delta_ux_min_um": dux_min,
            "delta_ux_max_um": dux_max,
            "delta_ux_max_abs_signed_um": dux_peak,
            "delta_ux_max_abs_node": dux_node,
            "delta_uy_min_um": duy_min,
            "delta_uy_max_um": duy_max,
            "delta_uy_max_abs_signed_um": duy_peak,
            "delta_uy_max_abs_node": duy_node,
            "delta_u_norm_max_um": du_norm_max,
            "delta_damage_min": dd_min,
            "delta_damage_max": dd_max,
            "delta_damage_max_abs_signed": dd_peak,
            "delta_damage_max_abs_node": dd_node,
        })

    summary = {
        "a_frames": len(frames_a),
        "b_frames": len(frames_b),
        "matched_frames": matched_count,
        "unavailable_frames": unavailable_count,
        "b_computed_range_um": [_norm_zero(b_min), _norm_zero(b_max)],
        "node_count": node_count,
        "cell_count": cell_count,
    }
    return rows, summary


def _format_cell(column, value):
    if value is None:
        return ""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value
    try:
        return bridge.format_number(value, column)
    except bridge.ResultError as error:
        raise ResultError(str(error)) from None


def render_comparison_csv(rows):
    """Sérialise les lignes de comparaison en CSV ASCII LF reproductible."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow([_format_cell(col, row[col]) for col in CSV_COLUMNS])
    text = buffer.getvalue()
    try:
        return text.encode("ascii")
    except UnicodeEncodeError as error:
        raise OutputError(
            f"caractère non ASCII dans comparison.csv : {error}") from error


def _write_bytes_fsync(path, data, max_bytes=MAX_OUTPUT_BYTES):
    if len(data) > max_bytes:
        raise OutputError(
            f"sortie trop volumineuse ({path.name}) : "
            f"{len(data)} > {max_bytes} octets")
    try:
        with Path(path).open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        raise OutputError(
            f"écriture impossible ({path.name}) : {error}") from error


def build_manifest(example_id, a_um, b_um, binary_info, summary, outputs_meta):
    """Construit le manifeste JSON reproductible (sans champ volatil)."""
    tool_sha256, _tool_bytes = _sha256_file(__file__)
    return {
        "schema_version": SCHEMA_VERSION,
        "format": FORMAT_NAME,
        "example": _model_parameters(
            example_id, summary["node_count"], summary["cell_count"]),
        "parameters": {
            "example_id": example_id,
            "a_um": _norm_zero(a_um),
            "b_um": _norm_zero(b_um),
            "steps": list(examples.STEPS),
        },
        "units": {
            "coordinates": "mm",
            "displacement": "um",
            "force": "N",
            "nodal_displacement": "um",
            "damage": "dimensionless",
            "signed_delta": "B - A",
        },
        "comparison_rules": {
            "direction": "A_to_B",
            "metric": "nearest_prescribed_displacement_um",
            "matching_tolerance_um": "8 * 2.220446049250313e-16 * max(1, abs(uA), max(abs(uB)))",
            "tie_break": [
                "smallest_b_displacement_um",
                "first_b_frame_index",
            ],
            "out_of_b_range": "unavailable_no_extrapolation",
            "signed_delta": "B - A",
            "percentages": False,
        },
        "binary": dict(binary_info),
        "provenance": {
            "tool": "ui/compare/run.py",
            "tool_sha256": tool_sha256,
            "solver_module": "ui.solver",
            "bridge_module": "ui.bridge.run",
            "bridge_format": f"CATORY {bridge.FORMAT_VERSION}",
            "solver_binary": "plane",
        },
        "summary": dict(summary),
        "checks": {
            "geometry_consistent": True,
            "all_values_finite": True,
            "no_extrapolation": True,
            "no_percentages": True,
            "catory_format_version": bridge.FORMAT_VERSION,
            "a_matches_b_mesh": True,
            "binary_unchanged_across_runs": True,
        },
        "outputs": outputs_meta,
    }


def _solve_one(internal_id, load_um, label, *, binary=None,
               timeout=HEAVY_TIMEOUT_S):
    try:
        return solver.solve(internal_id, load_um, binary=binary,
                            timeout=timeout)
    except solver.SolveRejected as error:
        raise InputError(f"calcul {label} : {error}") from error
    except solver.InvalidOutput as error:
        raise ResultError(f"calcul {label} : {error}") from error
    except (solver.SolverBusy, solver.SolverUnavailable,
            solver.SolverNonConvergent) as error:
        raise CompareError(f"calcul {label} : {error}") from error


def write_bundle(example_id, a_um, b_um, result_a, result_b, output_dir,
                 binary_info, *, max_bytes=MAX_OUTPUT_BYTES):
    """Écrit le dossier OUTPUT_DIR neuf (a.txt, b.txt, comparison.csv,
    manifest.json) sans écraser ni laisser de résultats partiels."""
    out_path = _validate_output_dir(output_dir)
    rows, summary = compare_results(example_id, result_a, result_b)
    csv_bytes = render_comparison_csv(rows)
    if len(csv_bytes) > max_bytes:
        raise OutputError(
            f"comparison.csv trop volumineux : {len(csv_bytes)} > {max_bytes}")

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OutputError(
            f"répertoire parent inaccessible : {error}") from error

    stage_dir = None
    created_output_dir = False
    try:
        stage_dir = Path(tempfile.mkdtemp(
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp"))
        try:
            bridge.write_result(
                example_id, a_um, result_a, stage_dir / "a.txt",
                max_bytes=max_bytes)
            bridge.write_result(
                example_id, b_um, result_b, stage_dir / "b.txt",
                max_bytes=max_bytes)
        except bridge.OutputError as error:
            raise OutputError(str(error)) from error
        except bridge.ResultError as error:
            raise ResultError(str(error)) from error
        except bridge.BridgeError as error:
            raise CompareError(str(error)) from error

        _write_bytes_fsync(stage_dir / "comparison.csv", csv_bytes,
                           max_bytes=max_bytes)

        a_sha, a_size = _sha256_file(stage_dir / "a.txt")
        b_sha, b_size = _sha256_file(stage_dir / "b.txt")
        csv_sha, csv_size = _sha256_file(stage_dir / "comparison.csv")

        outputs_meta = {
            "a.txt": {
                "format": f"CATORY {bridge.FORMAT_VERSION}",
                "bytes": a_size,
                "sha256": a_sha,
            },
            "b.txt": {
                "format": f"CATORY {bridge.FORMAT_VERSION}",
                "bytes": b_size,
                "sha256": b_sha,
            },
            "comparison.csv": {
                "format": "csv-ascii-lf",
                "bytes": csv_size,
                "sha256": csv_sha,
                "rows": len(rows),
            },
        }
        manifest = build_manifest(
            example_id, a_um, b_um, binary_info, summary, outputs_meta)
        manifest_bytes = (
            json.dumps(manifest, indent=2, sort_keys=True,
                       ensure_ascii=False) + "\n"
        ).encode("utf-8")
        _write_bytes_fsync(stage_dir / "manifest.json", manifest_bytes,
                           max_bytes=max_bytes)

        try:
            os.mkdir(out_path)
            created_output_dir = True
        except FileExistsError:
            raise OutputError(
                f"OUTPUT_DIR existe déjà (aucun écrasement autorisé) : "
                f"{out_path}") from None
        except OSError as error:
            raise OutputError(
                f"création de OUTPUT_DIR impossible : {error}") from error

        for name in OUTPUT_FILES:
            os.replace(stage_dir / name, out_path / name)
        os.rmdir(stage_dir)
        stage_dir = None
        return manifest
    except BaseException:
        if created_output_dir:
            shutil.rmtree(out_path, ignore_errors=True)
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _verify_binary_unchanged(expected_info, stage_label, *, binary=None):
    current = resolve_binary_info(binary=binary)
    if (current["sha256"] != expected_info["sha256"]
            or current["bytes"] != expected_info["bytes"]
            or current["path"] != expected_info["path"]):
        raise CompareError(
            f"binaire Blood plane modifié pendant le calcul {stage_label} : "
            f"empreinte attendue {expected_info['sha256']}, "
            f"observée {current['sha256']}")


def run(example_id, a_text, b_text, output_dir, *, binary=None,
        timeout=HEAVY_TIMEOUT_S, max_bytes=MAX_OUTPUT_BYTES):
    """Point d'entrée complet : validation, deux calculs verrouillés, export."""
    internal_id, a_um, b_um, out_path = validate_inputs(
        example_id, a_text, b_text, output_dir)
    binary_info = resolve_binary_info(binary=binary)
    result_a = _solve_one(
        internal_id, a_um, "A", binary=binary, timeout=timeout)
    _verify_binary_unchanged(binary_info, "A", binary=binary)
    result_b = _solve_one(
        internal_id, b_um, "B", binary=binary, timeout=timeout)
    _verify_binary_unchanged(binary_info, "B", binary=binary)
    return write_bundle(
        internal_id, a_um, b_um, result_a, result_b, out_path, binary_info,
        max_bytes=max_bytes)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 4:
        print(
            "erreur : usage attendu : python3 ui/compare/run.py ID A_UM B_UM "
            "OUTPUT_DIR",
            file=sys.stderr)
        return 2
    example_id, a_text, b_text, output_dir = args
    try:
        run(example_id, a_text, b_text, output_dir)
    except CompareError as error:
        print(f"erreur : {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("erreur : calcul interrompu", file=sys.stderr)
        return 130
    except Exception as error:  # noqa: BLE001
        print(
            f"erreur : échec inattendu ({type(error).__name__}) : {error}",
            file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
