#!/usr/bin/env python3
"""Validation et export atomique d'un dossier de comparaison ui/compare.

Usage :
    python3 ui/native/scripts/compare_bundle.py validate DOSSIER
    python3 ui/native/scripts/compare_bundle.py export SOURCE DESTINATION

La validation ne lit que les quatre fichiers fixes du contrat (`a.txt`,
`b.txt`, `comparison.csv`, `manifest.json`), avec une taille bornée. Elle
réutilise les fonctions de calcul d'écarts et de sérialisation CSV de
`ui/compare/run.py` sans exécuter aucun contenu fourni par le dossier.
L'export valide la source avant de créer quoi que ce soit, écrit les quatre
fichiers dans un répertoire de staging voisin puis publie le dossier complet
par renommage atomique sans remplacer une cible existante.
"""

import csv
import errno
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.compare import run as compare  # noqa: E402

BUNDLE_FILES = ("a.txt", "b.txt", "comparison.csv", "manifest.json")
OUTPUT_FILES = ("a.txt", "b.txt", "comparison.csv")
MAX_FILE_BYTES = 16 * 1024 * 1024
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_NUMBER = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
_INTEGER = re.compile(r"(?:0|[1-9]\d*)\Z")


class BundleError(Exception):
    """Erreur signalée en français sur stderr, avec un code non nul."""


class ValidationError(BundleError):
    """Dossier absent, illisible, corrompu ou incohérent."""


class ExportError(BundleError):
    """Destination existante ou écriture atomique impossible."""


def _read_bounded(path, label):
    try:
        with Path(path).open("rb") as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
    except OSError as error:
        raise ValidationError(
            f"{label} manquant ou illisible : {error.strerror or error}") from None
    if len(data) > MAX_FILE_BYTES:
        raise ValidationError(
            f"{label} trop volumineux : plus de {MAX_FILE_BYTES} octets")
    return data


def _reject_constant(text):
    raise ValueError(f"constante non finie {text!r}")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"clé dupliquée {key!r}")
        result[key] = value
    return result


def _load_manifest(raw):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValidationError("manifest.json : UTF-8 attendu") from None
    try:
        manifest = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, json.JSONDecodeError) as error:
        raise ValidationError(f"manifest.json invalide : {error}") from None
    if not isinstance(manifest, dict):
        raise ValidationError("manifest.json : objet JSON attendu")
    return manifest


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"manifest.json : {label} doit être un nombre")
    number = float(value)
    if not math.isfinite(number):
        raise ValidationError(f"manifest.json : {label} doit être fini")
    return number


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"manifest.json : {label} doit être un entier")
    if value < 0:
        raise ValidationError(f"manifest.json : {label} doit être positif")
    return value


def _parse_number(token, label, line):
    if not _NUMBER.fullmatch(token):
        raise ValidationError(f"{label} ligne {line} : nombre invalide {token!r}")
    value = float(token)
    if not math.isfinite(value):
        raise ValidationError(f"{label} ligne {line} : nombre non fini")
    return 0.0 if value == 0.0 else value


def _parse_index(token, label, line):
    if not _INTEGER.fullmatch(token):
        raise ValidationError(f"{label} ligne {line} : entier invalide {token!r}")
    return int(token)


def _parse_catory1(raw, label):
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ValidationError(f"{label} : ASCII attendu") from None
    if "\r" in text or not text.endswith("\n"):
        raise ValidationError(f"{label} : fins de ligne LF et saut final attendus")
    lines = text.split("\n")[:-1]

    def line_at(index, count, name=""):
        if index >= len(lines):
            raise ValidationError(f"{label} : fichier tronqué à la ligne {index + 1}")
        line = lines[index]
        parts = line.split(" ")
        if len(parts) != count or any(part == "" for part in parts):
            expected = (
                f" : {name} attendu" if name else
                f" : {count} champs attendus, {len(parts)} lus"
            )
            raise ValidationError(f"{label} ligne {index + 1}{expected}")
        return parts

    at = 0
    head = line_at(at, 2)
    if head != ["CATORY", "1"]:
        raise ValidationError(f"{label} : en-tête CATORY 1 attendu")
    at += 1

    keyword = line_at(at, 2)
    if keyword[0] != "NODES":
        raise ValidationError(f"{label} : NODES attendu")
    node_count = _parse_index(keyword[1], label, at + 1)
    if node_count == 0 or node_count > compare.bridge.MAX_NODES:
        raise ValidationError(f"{label} : nombre de nœuds hors limites")
    at += 1
    for _ in range(node_count):
        parts = line_at(at, 2)
        _parse_number(parts[0], label, at + 1)
        _parse_number(parts[1], label, at + 1)
        at += 1

    keyword = line_at(at, 2)
    if keyword[0] != "CELLS":
        raise ValidationError(f"{label} : CELLS attendu")
    cell_count = _parse_index(keyword[1], label, at + 1)
    if cell_count == 0 or cell_count > compare.bridge.MAX_NODES:
        raise ValidationError(f"{label} : nombre de cellules hors limites")
    at += 1
    for _ in range(cell_count):
        parts = line_at(at, 3)
        for token in parts:
            node = _parse_index(token, label, at + 1)
            if node >= node_count:
                raise ValidationError(
                    f"{label} ligne {at + 1} : indice de nœud hors maillage")
        at += 1

    keyword = line_at(at, 2)
    if keyword[0] != "FRAMES":
        raise ValidationError(f"{label} : FRAMES attendu")
    frame_count = _parse_index(keyword[1], label, at + 1)
    if frame_count == 0 or frame_count > compare.bridge.MAX_FRAMES:
        raise ValidationError(f"{label} : nombre d'états hors limites")
    at += 1
    frames = []
    damaged_total = 0
    total_values = 0
    for _ in range(frame_count):
        header_line = at + 1
        header = line_at(at, 3)
        if header[0] != "FRAME":
            raise ValidationError(f"{label} ligne {header_line} : FRAME attendu")
        displacement = _parse_number(header[1], label, header_line)
        force = _parse_number(header[2], label, header_line)
        if force < 0.0:
            raise ValidationError(f"{label} ligne {header_line} : force négative")
        at += 1
        u_values = []
        damage_values = []
        for _node in range(node_count):
            parts = line_at(at, 3)
            ux = _parse_number(parts[0], label, at + 1)
            uy = _parse_number(parts[1], label, at + 1)
            dmg = _parse_number(parts[2], label, at + 1)
            if dmg != -1.0:
                if dmg < 0.0 or dmg > 1.0:
                    raise ValidationError(
                        f"{label} ligne {at + 1} : endommagement hors de [0, 1]")
                damaged_total += 1
            total_values += 1
            u_values.append([ux, uy])
            damage_values.append(dmg)
            at += 1
        frame = {
            "displacement_um": displacement,
            "force_n": force,
            "u_um": u_values,
            "damage": None if all(value == -1.0 for value in damage_values)
            else damage_values,
        }
        frames.append(frame)

    if at >= len(lines) or lines[at] != "END" or at != len(lines) - 1:
        raise ValidationError(f"{label} : marqueur END ou contenu final invalide")
    if damaged_total not in (0, total_values):
        raise ValidationError(
            f"{label} : endommagement présent sur une partie des nœuds seulement")
    if damaged_total != 0:
        # Toutes les frames doivent porter un dommage complet.
        for frame in frames:
            if frame["damage"] is None:
                raise ValidationError(
                    f"{label} : endommagement présent sur une partie des états seulement")
    return frames, node_count, cell_count


def _validate_manifest_contract(manifest, example_id, a_um, b_um, steps):
    schema = manifest.get("schema_version")
    if isinstance(schema, bool) or schema != compare.SCHEMA_VERSION:
        raise ValidationError("manifest.json : schéma de comparaison non supporté")
    if manifest.get("format") != compare.FORMAT_NAME:
        raise ValidationError("manifest.json : format de comparaison inattendu")

    expected_keys = {
        "schema_version", "format", "example", "parameters", "units",
        "comparison_rules", "binary", "provenance", "summary", "checks",
        "outputs",
    }
    missing = expected_keys - set(manifest)
    if missing:
        raise ValidationError(
            "manifest.json : champs manquants : " + ", ".join(sorted(missing)))

    units = manifest.get("units")
    expected_units = {
        "coordinates": "mm",
        "displacement": "um",
        "force": "N",
        "nodal_displacement": "um",
        "damage": "dimensionless",
        "signed_delta": "B - A",
    }
    if not isinstance(units, dict) or any(
            units.get(key) != value for key, value in expected_units.items()):
        raise ValidationError("manifest.json : unités incohérentes")

    rules = manifest.get("comparison_rules")
    if not isinstance(rules, dict):
        raise ValidationError("manifest.json : règles de comparaison absentes")
    expected_rules = {
        "direction": "A_to_B",
        "metric": "nearest_prescribed_displacement_um",
        "tie_break": ["smallest_b_displacement_um", "first_b_frame_index"],
        "out_of_b_range": "unavailable_no_extrapolation",
        "signed_delta": "B - A",
        "percentages": False,
    }
    if any(rules.get(key) != value for key, value in expected_rules.items()):
        raise ValidationError("manifest.json : règles de comparaison incohérentes")
    if "matching_tolerance_um" in rules and rules["matching_tolerance_um"] != (
            "8 * 2.220446049250313e-16 * max(1, abs(uA), max(abs(uB)))"):
        raise ValidationError("manifest.json : tolérance d'appariement incohérente")

    binary = manifest.get("binary")
    if not isinstance(binary, dict):
        raise ValidationError("manifest.json : bloc binary absent")
    if binary.get("name") != "plane":
        raise ValidationError("manifest.json : solveur binaire inattendu")
    for field in ("origin", "path", "sha256"):
        if not isinstance(binary.get(field), str) or not binary[field]:
            raise ValidationError(f"manifest.json : binary.{field} invalide")
    if not _HEX64.fullmatch(binary["sha256"]):
        raise ValidationError("manifest.json : binary.sha256 invalide")
    _integer(binary.get("bytes"), "binary.bytes")

    provenance = manifest.get("provenance")
    expected_provenance = {
        "tool": "ui/compare/run.py",
        "solver_module": "ui.solver",
        "bridge_module": "ui.bridge.run",
        "bridge_format": "CATORY 1",
        "solver_binary": "plane",
    }
    if not isinstance(provenance, dict) or any(
            provenance.get(key) != value
            for key, value in expected_provenance.items()):
        raise ValidationError("manifest.json : provenance incohérente")
    tool_sha = provenance.get("tool_sha256")
    if not isinstance(tool_sha, str) or not _HEX64.fullmatch(tool_sha):
        raise ValidationError("manifest.json : provenance.tool_sha256 invalide")

    checks = manifest.get("checks")
    if not isinstance(checks, dict):
        raise ValidationError("manifest.json : contrôles absents")
    for key in ("geometry_consistent", "all_values_finite", "no_extrapolation",
                "no_percentages", "a_matches_b_mesh"):
        if checks.get(key) is not True:
            raise ValidationError(f"manifest.json : contrôle {key} non validé")
    version = checks.get("catory_format_version")
    if isinstance(version, bool) or version != compare.bridge.FORMAT_VERSION:
        raise ValidationError("manifest.json : version de format incohérente")
    if "binary_unchanged_across_runs" in checks and (
            checks["binary_unchanged_across_runs"] is not True):
        raise ValidationError(
            "manifest.json : binaire modifié pendant les calculs")

    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict) or parameters.get("example_id") != example_id:
        raise ValidationError("manifest.json : paramètres d'exemple incohérents")
    if _finite(parameters.get("a_um"), "parameters.a_um") != a_um:
        raise ValidationError("manifest.json : paramètre a_um incohérent")
    if _finite(parameters.get("b_um"), "parameters.b_um") != b_um:
        raise ValidationError("manifest.json : paramètre b_um incohérent")
    manifest_steps = parameters.get("steps")
    if not isinstance(manifest_steps, list) or len(manifest_steps) != len(steps):
        raise ValidationError("manifest.json : étapes incohérentes")
    for expected, value in zip(steps, manifest_steps):
        if _finite(value, "parameters.steps") != expected:
            raise ValidationError("manifest.json : étapes incohérentes")


def _validate_outputs(manifest, raw, rows):
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != set(OUTPUT_FILES):
        raise ValidationError(
            "manifest.json : bloc outputs incomplet ou inattendu")
    for name in OUTPUT_FILES:
        meta = outputs[name]
        if not isinstance(meta, dict):
            raise ValidationError(f"manifest.json : métadonnées de {name} absentes")
        data = raw[name]
        digest = hashlib.sha256(data).hexdigest()
        if meta.get("sha256") != digest:
            raise ValidationError(
                f"manifest.json : empreinte sha256 de {name} différente")
        if _integer(meta.get("bytes"), f"outputs.{name}.bytes") != len(data):
            raise ValidationError(
                f"manifest.json : taille de {name} incohérente")
        expected_format = "csv-ascii-lf" if name == "comparison.csv" else "CATORY 1"
        if meta.get("format") != expected_format:
            raise ValidationError(
                f"manifest.json : format de {name} incohérent")
    csv_rows = outputs["comparison.csv"].get("rows")
    if _integer(csv_rows, "outputs.comparison.csv.rows") != len(rows):
        raise ValidationError(
            "manifest.json : nombre de lignes CSV incohérent")


def _parse_csv_rows(raw):
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ValidationError("comparison.csv : ASCII attendu") from None
    if "\r" in text or not text.endswith("\n"):
        raise ValidationError(
            "comparison.csv : fins de ligne LF et saut final attendus")
    try:
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
    except csv.Error as error:
        raise ValidationError(f"comparison.csv invalide : {error}") from None
    if not rows or tuple(rows[0]) != compare.CSV_COLUMNS:
        raise ValidationError("comparison.csv : en-tête inattendu")
    for index, row in enumerate(rows[1:], start=1):
        if len(row) != len(compare.CSV_COLUMNS):
            raise ValidationError(
                f"comparison.csv ligne {index + 1} : nombre de colonnes inattendu")
        if row[3] not in (compare.STATUS_MATCHED, compare.STATUS_OUT_OF_RANGE):
            raise ValidationError(
                f"comparison.csv ligne {index + 1} : statut inconnu")
    return len(rows) - 1


def validate_bundle(directory):
    """Valide le dossier complet et retourne les octets des quatre fichiers."""
    if not isinstance(directory, (str, os.PathLike)):
        raise ValidationError("dossier de comparaison invalide")
    source = Path(directory)
    try:
        if not source.is_dir():
            raise ValidationError(
                f"dossier de comparaison introuvable : {source.name}")
    except OSError as error:
        raise ValidationError(
            f"dossier de comparaison illisible : {error.strerror or error}") from None

    raw = {
        name: _read_bounded(source / name, name)
        for name in BUNDLE_FILES
    }
    manifest = _load_manifest(raw["manifest.json"])

    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        raise ValidationError("manifest.json : bloc parameters absent")
    example_id = parameters.get("example_id")
    if example_id not in (compare.examples.ELASTIC_ID,
                          compare.examples.DAMAGE_ID):
        raise ValidationError("manifest.json : exemple inconnu")
    a_um = _finite(parameters.get("a_um"), "parameters.a_um")
    b_um = _finite(parameters.get("b_um"), "parameters.b_um")
    steps = list(compare.examples.STEPS)
    _validate_manifest_contract(manifest, example_id, a_um, b_um, steps)

    frames_a, nodes_a, cells_a = _parse_catory1(raw["a.txt"], "a.txt")
    frames_b, nodes_b, cells_b = _parse_catory1(raw["b.txt"], "b.txt")
    for label, frames, load_um in (
            ("a.txt", frames_a, a_um), ("b.txt", frames_b, b_um)):
        if len(frames) != len(steps):
            raise ValidationError(
                f"{label} : nombre d'états différent du manifeste")
        for index, (frame, step) in enumerate(zip(frames, steps)):
            expected = load_um * step
            if frame["displacement_um"] != expected:
                raise ValidationError(
                    f"{label} : déplacement de l'état {index} incohérent "
                    "avec les paramètres du manifeste")
    if nodes_a != nodes_b or cells_a != cells_b:
        raise ValidationError("les maillages de a.txt et b.txt diffèrent")

    result_a = {"frames": frames_a}
    result_b = {"frames": frames_b}
    try:
        rows, summary = compare.compare_results(
            example_id, result_a, result_b)
    except compare.CompareError as error:
        raise ValidationError(f"données invalides : {error}") from None

    expected_example = compare._model_parameters(
        example_id, summary["node_count"], summary["cell_count"])
    if manifest.get("example") != expected_example:
        raise ValidationError("manifest.json : modèle d'exemple incohérent")
    if manifest.get("summary") != summary:
        raise ValidationError("manifest.json : résumé incohérent")

    csv_count = _parse_csv_rows(raw["comparison.csv"])
    if csv_count != len(rows):
        raise ValidationError(
            "comparison.csv : nombre de lignes incohérent")
    try:
        expected_csv = compare.render_comparison_csv(rows)
    except compare.CompareError as error:
        raise ValidationError(f"comparison.csv incohérent : {error}") from None
    if raw["comparison.csv"] != expected_csv:
        raise ValidationError(
            "comparison.csv incohérent avec les données de a.txt et b.txt")
    _validate_outputs(manifest, raw, rows)
    return raw


def _write_file(path, data):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError(errno.EIO, "écriture incomplète")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_directory(path):
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_noreplace(stage, dest):
    if os.path.lexists(dest):
        raise ExportError(
            f"dossier d'export déjà existant (aucun écrasement) : {dest.name}")
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            renameat2 = libc.renameat2
        except (AttributeError, OSError):
            renameat2 = None
        if renameat2 is not None:
            renameat2.argtypes = [
                ctypes.c_int, ctypes.c_char_p,
                ctypes.c_int, ctypes.c_char_p, ctypes.c_uint,
            ]
            renameat2.restype = ctypes.c_int
            rc = renameat2(
                -100, os.fsencode(stage), -100, os.fsencode(dest), 1)
            if rc == 0:
                return
            code = ctypes.get_errno()
            if code == errno.EEXIST:
                raise ExportError(
                    "dossier d'export déjà existant (aucun écrasement)")
            if code not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
                raise OSError(code, os.strerror(code))
    if os.path.lexists(dest):
        raise ExportError(
            f"dossier d'export déjà existant (aucun écrasement) : {dest.name}")
    os.rename(stage, dest)


def export_bundle(source, destination):
    """Valide la source puis publie une copie complète sans écrasement."""
    raw = validate_bundle(source)
    if not isinstance(destination, (str, os.PathLike)):
        raise ExportError("destination d'export invalide")
    raw_dest = os.fspath(destination)
    if not raw_dest or not raw_dest.strip():
        raise ExportError("destination d'export vide")
    dest = Path(raw_dest)
    if dest.name in ("", ".", "..") or dest == dest.parent:
        raise ExportError(f"destination d'export invalide : {raw_dest!r}")
    if os.path.lexists(dest):
        raise ExportError(
            f"dossier d'export déjà existant (aucun écrasement) : {dest.name}")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ExportError(
            f"répertoire parent inaccessible : {error.strerror or error}") from None

    stage = None
    try:
        stage = Path(tempfile.mkdtemp(
            dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp"))
        for name in BUNDLE_FILES:
            _write_file(stage / name, raw[name])
        _fsync_directory(stage)
        _publish_noreplace(stage, dest)
        stage = None
        try:
            _fsync_directory(dest.parent)
        except OSError:
            pass
        return dest
    except BundleError:
        raise
    except OSError as error:
        raise ExportError(
            f"écriture atomique impossible : {error.strerror or error}") from None
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        print(
            "erreur : usage attendu : compare_bundle.py validate DOSSIER | "
            "export SOURCE DESTINATION",
            file=sys.stderr)
        return 2
    command = args[0]
    try:
        if command == "validate" and len(args) == 2:
            validate_bundle(args[1])
        elif command == "export" and len(args) == 3:
            export_bundle(args[1], args[2])
        else:
            print(
                "erreur : usage attendu : compare_bundle.py validate DOSSIER | "
                "export SOURCE DESTINATION",
                file=sys.stderr)
            return 2
    except BundleError as error:
        print(f"erreur : {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("erreur : opération interrompue", file=sys.stderr)
        return 130
    except Exception as error:  # noqa: BLE001
        print(
            f"erreur : échec inattendu ({type(error).__name__}) : {error}",
            file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
