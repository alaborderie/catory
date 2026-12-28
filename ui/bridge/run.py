#!/usr/bin/env python3
"""Adaptateur texte Catory pour l'application native et le rendu Bloodshot.

Usage depuis la racine du dépôt :

    python3 ui/bridge/run.py ID LOAD_UM OUTPUT

L'adaptateur ne calcule rien lui-même : il passe par `ui.solver.solve`, qui
valide la requête, prend le verrou partagé `/tmp/catory-heavy.lock` et lance
le vrai solveur Blood `plane` via `ui.examples`. Le fichier de sortie est écrit
de façon atomique (fichier temporaire dans le même répertoire puis
`os.replace`), en ASCII, lignes LF, jetons séparés par une seule espace.
"""

import math
import os
import re
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui import examples, solver  # noqa: E402

FORMAT_VERSION = 1
MAX_FRAMES = solver.MAX_FRAMES
MAX_NODES = solver.MAX_NODES
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
HEAVY_TIMEOUT_S = solver.HEAVY_TIMEOUT_S

ALIASES = {
    "elastic-strip": examples.ELASTIC_ID,
    "at2-strip": examples.DAMAGE_ID,
}
EXAMPLE_IDS = (examples.ELASTIC_ID, examples.DAMAGE_ID)
_LOAD_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


class BridgeError(Exception):
    """Erreur signalée en français sur stderr, avec un code non nul."""


class UsageError(BridgeError):
    """Arguments de ligne de commande invalides."""


class InputError(BridgeError):
    """Identifiant ou charge invalides."""


class ResultError(BridgeError):
    """Géométrie ou résultat du solveur non conforme au contrat."""


class OutputError(BridgeError):
    """Sortie impossible à écrire ou trop volumineuse."""


def resolve_example(name):
    """Traduit un identifiant public vers l'identifiant interne."""
    if name in ALIASES:
        return ALIASES[name]
    if name in EXAMPLE_IDS:
        return name
    raise InputError(
        f"exemple inconnu : {name!r} (attendu : elastic-strip ou at2-strip)")


def parse_load(text):
    """Convertit LOAD_UM en flottant fini, sans notation exotique."""
    if not isinstance(text, str) or not _LOAD_RE.fullmatch(text):
        raise InputError(f"LOAD_UM invalide : {text!r}")
    try:
        value = float(text)
    except ValueError:
        raise InputError(f"LOAD_UM invalide : {text!r}") from None
    if not math.isfinite(value):
        raise InputError("LOAD_UM doit être un nombre fini")
    return value


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResultError(f"{label} doit être un nombre")
    number = float(value)
    if not math.isfinite(number):
        raise ResultError(f"{label} doit être un nombre fini")
    return number


def format_number(value, label):
    """Format décimal précis, sans exposant, qui relit le même flottant."""
    number = _number(value, label)
    if number == 0.0:
        return "0.0"
    text = repr(number)
    if "e" in text or "E" in text:
        text = format(Decimal(text), "f")
    if "." not in text:
        text += ".0"
    return text


def _validate_geometry(example_id):
    try:
        _mesh, nodes, cells = examples.geometry(example_id)
    except Exception as error:  # noqa: BLE001
        raise ResultError(
            f"géométrie indisponible pour {example_id!r} : {error}") from error
    if not isinstance(nodes, (list, tuple)) or not nodes:
        raise ResultError("géométrie sans nœuds")
    if len(nodes) > MAX_NODES:
        raise ResultError(
            f"trop de nœuds : {len(nodes)} (maximum {MAX_NODES})")
    clean_nodes = []
    for index, pair in enumerate(nodes):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ResultError(f"nœud {index} : coordonnées invalides")
        clean_nodes.append((
            _number(pair[0], f"x_mm du nœud {index}"),
            _number(pair[1], f"y_mm du nœud {index}"),
        ))
    if not isinstance(cells, (list, tuple)) or not cells:
        raise ResultError("géométrie sans cellules")
    clean_cells = []
    for index, cell in enumerate(cells):
        if not isinstance(cell, (list, tuple)) or len(cell) != 3:
            raise ResultError(f"cellule {index} : trois indices attendus")
        triangle = []
        for corner in cell:
            if isinstance(corner, bool) or not isinstance(corner, int):
                raise ResultError(
                    f"cellule {index} : indice de nœud non entier")
            if not (0 <= corner < len(clean_nodes)):
                raise ResultError(
                    f"cellule {index} : indice de nœud hors limites")
            triangle.append(corner)
        clean_cells.append(tuple(triangle))
    return clean_nodes, clean_cells


def _validate_result(example_id, result, node_count):
    if not isinstance(result, dict) or set(result) != {"frames"}:
        raise ResultError("résultat sans liste frames")
    frames = result["frames"]
    if not isinstance(frames, list) or not frames:
        raise ResultError("résultat sans frame")
    if len(frames) > MAX_FRAMES:
        raise ResultError(
            f"trop de frames : {len(frames)} (maximum {MAX_FRAMES})")
    elastic = example_id == examples.ELASTIC_ID
    clean_frames = []
    for frame_index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ResultError(f"frame {frame_index} invalide")
        expected = {"displacement_um", "force_n", "u_um", "damage"}
        if set(frame) != expected:
            raise ResultError(f"frame {frame_index} : champs inattendus")
        displacement = _number(
            frame["displacement_um"],
            f"displacement_um de la frame {frame_index}")
        force = _number(
            frame["force_n"], f"force_n de la frame {frame_index}")
        if force < 0.0:
            raise ResultError(f"force_n négative à la frame {frame_index}")
        u_um = frame["u_um"]
        if not isinstance(u_um, (list, tuple)) or len(u_um) != node_count:
            raise ResultError(
                f"frame {frame_index} : déplacement nodal de mauvaise taille")
        clean_u = []
        for node_index, pair in enumerate(u_um):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ResultError(
                    f"frame {frame_index} : déplacement invalide au nœud "
                    f"{node_index}")
            clean_u.append((
                _number(
                    pair[0],
                    f"ux_um de la frame {frame_index}, nœud {node_index}"),
                _number(
                    pair[1],
                    f"uy_um de la frame {frame_index}, nœud {node_index}"),
            ))
        damage = frame["damage"]
        if elastic:
            if damage is not None:
                raise ResultError(
                    f"frame {frame_index} : damage doit être absent")
            clean_damage = None
        else:
            if not isinstance(damage, (list, tuple)) or len(damage) != node_count:
                raise ResultError(
                    f"frame {frame_index} : damage de mauvaise taille")
            cleaned = []
            for node_index, value in enumerate(damage):
                number = _number(
                    value,
                    f"damage de la frame {frame_index}, nœud {node_index}")
                if not (0.0 <= number <= 1.0):
                    raise ResultError(
                        f"frame {frame_index} : damage hors de [0, 1] au "
                        f"nœud {node_index}")
                cleaned.append(number)
            clean_damage = cleaned
        clean_frames.append((displacement, force, clean_u, clean_damage))
    return clean_frames


def _iter_lines(nodes, cells, frames):
    """Génère les lignes du contrat à partir de données déjà validées."""
    yield f"CATORY {FORMAT_VERSION}"
    yield f"NODES {len(nodes)}"
    for index, (x_mm, y_mm) in enumerate(nodes):
        yield (
            format_number(x_mm, f"x_mm du nœud {index}") + " " +
            format_number(y_mm, f"y_mm du nœud {index}"))
    yield f"CELLS {len(cells)}"
    for i, j, k in cells:
        yield f"{i} {j} {k}"
    yield f"FRAMES {len(frames)}"
    for frame_index, (displacement, force, u_nodes, damage) in enumerate(frames):
        yield (
            "FRAME " +
            format_number(
                displacement, f"displacement_um de la frame {frame_index}") +
            " " + format_number(force, f"force_n de la frame {frame_index}"))
        for node_index, (ux, uy) in enumerate(u_nodes):
            damage_text = (
                "-1" if damage is None
                else format_number(
                    damage[node_index],
                    f"damage de la frame {frame_index}, nœud {node_index}"))
            yield (
                format_number(
                    ux, f"ux_um de la frame {frame_index}, nœud {node_index}") +
                " " + format_number(
                    uy,
                    f"uy_um de la frame {frame_index}, nœud {node_index}") +
                " " + damage_text)
    yield "END"


def write_result(example_id, load_um, result, output_path,
                 max_bytes=MAX_OUTPUT_BYTES):
    """Valide puis écrit atomiquement le résultat au format texte."""
    output_path = Path(output_path)
    if not output_path.name or str(output_path).endswith(os.sep):
        raise OutputError(f"chemin de sortie invalide : {output_path}")
    # Valider toute la structure avant de toucher au système de fichiers.
    nodes, cells = _validate_geometry(example_id)
    frames = _validate_result(example_id, result, len(nodes))
    lines = _iter_lines(nodes, cells, frames)

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OutputError(
            f"répertoire de sortie inaccessible : {error}") from error
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp")
        with os.fdopen(descriptor, "wb") as handle:
            written = 0
            for line in lines:
                try:
                    chunk = (line + "\n").encode("ascii")
                except UnicodeEncodeError as error:
                    raise OutputError(
                        f"caractère non ASCII dans la sortie : {error}") from error
                written += len(chunk)
                if written > max_bytes:
                    raise OutputError(
                        f"sortie trop volumineuse : plus de {max_bytes} octets")
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output_path)
        temporary = None
    except BridgeError:
        raise
    except OSError as error:
        raise OutputError(f"écriture atomique impossible : {error}") from error
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def run(example_id, load_text, output_path):
    """Point d'entrée complet : validation, calcul verrouillé, écriture."""
    internal_id = resolve_example(example_id)
    load_um = parse_load(load_text)
    try:
        result = solver.solve(
            internal_id, load_um, timeout=HEAVY_TIMEOUT_S)
    except solver.SolveRejected as error:
        raise InputError(str(error)) from error
    except solver.InvalidOutput as error:
        raise ResultError(str(error)) from error
    except (solver.SolverBusy, solver.SolverUnavailable,
            solver.SolverNonConvergent) as error:
        raise BridgeError(str(error)) from error
    write_result(internal_id, load_um, result, output_path)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 3:
        print(
            "erreur : usage attendu : python3 ui/bridge/run.py ID LOAD_UM "
            "OUTPUT",
            file=sys.stderr)
        return 2
    example_id, load_text, output_path = args
    try:
        run(example_id, load_text, output_path)
    except BridgeError as error:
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
