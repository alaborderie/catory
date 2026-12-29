"""Prépare la scène GLB et le plan Bloodshot d'une comparaison A/B réelle.

Lit un dossier produit par `ui/compare/run.py` (`manifest.json`, `a.txt`,
`b.txt`, `comparison.csv`), vérifie les empreintes SHA-256, les unités, les
règles et la concordance complète du CSV sans extrapolation, puis génère :
- `scene.glb` (champs A et B sur la même échelle viridis, courbes F(u)
  superposées et légendes géométriques),
- `plan.txt` (textes écran et ancrés pour le film Bloodshot),
- `manifest.json` (provenance, empreintes, états et limites).

Aucune physique n'est calculée ni extrapolée ici.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.glb.glb import decode_glb  # noqa: E402

# Caméra frontale fixe (axe +Z) : plan z = 0 sans distorsion de perspective.
TARGET = (0.95, 0.06, 0.0)
BACK = (0.0, 0.0, 1.0)
DISTANCE = 5.0
FOV_DEG = 14.5
DEFAULT_AMPLIFICATION = 100.0

DATASETS = {
    "at2": (Path("ui/compare/out/at2"), Path("ui/bloodshot/out/compare/at2")),
    "elastic": (Path("ui/compare/out/elastic"), Path("ui/bloodshot/out/compare/elastic")),
    "at2-offset": (Path("ui/compare/out/93e6d91/at2-offset"), Path("ui/bloodshot/out/compare/93e6d91/at2-offset")),
}

MATCH_ULP_FACTOR = 8.0
FLOAT64_EPS = 2.220446049250313e-16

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

EXPECTED_UNITS = {
    "coordinates": "mm",
    "damage": "dimensionless",
    "displacement": "um",
    "force": "N",
    "nodal_displacement": "um",
    "signed_delta": "B - A",
}

# Contrat historique (exports produits avant l'ajout de l'intégrité binaire et
# de la tolérance d'appariement) : ces exports ne portent aucune garantie sur
# ces deux points et ne doivent pas se voir attribuer de clés inventées.
HISTORICAL_CHECKS = {
    "a_matches_b_mesh": True,
    "all_values_finite": True,
    "catory_format_version": 1,
    "geometry_consistent": True,
    "no_extrapolation": True,
    "no_percentages": True,
}

HISTORICAL_RULES = {
    "direction": "A_to_B",
    "metric": "nearest_prescribed_displacement_um",
    "out_of_b_range": "unavailable_no_extrapolation",
    "percentages": False,
    "signed_delta": "B - A",
    "tie_break": ["smallest_b_displacement_um", "first_b_frame_index"],
}

MATCHING_TOLERANCE_UM = (
    "8 * 2.220446049250313e-16 * max(1, abs(uA), max(abs(uB)))"
)

# Contrat complet actuel (ui/compare/run.py à e780a5b et suivants).
CURRENT_CHECKS = {
    **HISTORICAL_CHECKS,
    "binary_unchanged_across_runs": True,
}

CURRENT_RULES = {
    **HISTORICAL_RULES,
    "matching_tolerance_um": MATCHING_TOLERANCE_UM,
}

# Alias du contrat courant, conservé pour les appelants existants.
EXPECTED_CHECKS = CURRENT_CHECKS
EXPECTED_RULES = CURRENT_RULES

MANIFEST_KEYS = {
    "binary",
    "checks",
    "comparison_rules",
    "example",
    "format",
    "outputs",
    "parameters",
    "provenance",
    "schema_version",
    "summary",
    "units",
}

EXAMPLE_KEYS = {
    "at2",
    "cell_count",
    "height_m",
    "id",
    "length_m",
    "max_um",
    "min_um",
    "node_count",
    "nx",
    "ny",
    "plane_stress",
    "poisson",
    "steps",
    "thickness_m",
    "title",
    "young_pa",
}

AT2_PARAMETER_KEYS = {"gc_j_m2", "internal_length_m", "residual_eta"}
PARAMETERS_KEYS = {"a_um", "b_um", "example_id", "steps"}
SUMMARY_KEYS = {
    "a_frames",
    "b_frames",
    "b_computed_range_um",
    "cell_count",
    "matched_frames",
    "node_count",
    "unavailable_frames",
}
OUTPUTS_KEYS = {"a.txt", "b.txt", "comparison.csv"}
TEXT_OUTPUT_KEYS = {"bytes", "format", "sha256"}
CSV_OUTPUT_KEYS = {"bytes", "format", "rows", "sha256"}
BINARY_KEYS = {"bytes", "name", "origin", "path", "sha256"}
PROVENANCE_KEYS = {
    "bridge_format",
    "bridge_module",
    "solver_binary",
    "solver_module",
    "tool",
    "tool_sha256",
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Palette viridis (matplotlib, domaine public CC0), arrêts sRGB 8 bits.
VIRIDIS = ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))

# Couleurs linéaires pour repères et courbes superposées (contraste fort sur fond gris 202).
EDGE_RGB = (0.02, 0.02, 0.02)
GRID_RGB = (0.32, 0.32, 0.34)
CURVE_A_RGB = (0.015, 0.10, 0.42)   # bleu profond A
CURVE_B_RGB = (0.68, 0.11, 0.01)    # vermillon B
LIMIT_RGB = (0.45, 0.04, 0.04)      # borne max(B)
HIGHLIGHT_RGB = (0.02, 0.02, 0.02)  # marqueur état courant
UNAVAIL_RGB = (0.28, 0.28, 0.30)    # croix hors plage B

# Emplacements monde (mètres, z = 0) pour 1920x1080 (coordonnées logiques 960x540).
FIELD_A_ORIGIN = (0.0, 0.20)
FIELD_B_ORIGIN = (0.0, -0.10)
COLORBAR_CENTER = (0.425, -0.225, 0.0)
COLORBAR_WIDTH = 0.85
COLORBAR_HEIGHT = 0.026
PLOT_BOX = (1.22, 0.04, 1.92, 0.40)  # (x0, y0, x1, y1)


class InputError(ValueError):
    """Erreur d'entrée, d'empreinte, d'unité ou de concordance."""


def linear(channel: float) -> float:
    c = channel / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def colour(value: float, top: float) -> tuple[float, float, float]:
    """Couleur linéaire viridis de value dans [0, top]."""
    if not (math.isfinite(value) and math.isfinite(top) and top > 0.0):
        raise InputError(f"échelle de couleur invalide : {value} / {top}")
    if not (-1e-9 <= value <= top * (1.0 + 1e-6)):
        raise InputError(f"valeur hors échelle commune : {value} / {top}")
    s = min(max(value / top, 0.0), 1.0) * (len(VIRIDIS) - 1)
    i = min(int(s), len(VIRIDIS) - 2)
    f = s - i
    return tuple(
        linear(VIRIDIS[i][k] * (1.0 - f) + VIRIDIS[i + 1][k] * f)
        for k in range(3)
    )


def _check_sha256_hex(value: object, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.match(value):
        raise InputError(f"{label} : empreinte SHA-256 invalide")
    return value


def _check_file_hash(path: Path, expected_sha: str, expected_bytes: int) -> bytes:
    if not path.is_file():
        raise InputError(f"fichier requis absent : {path.name}")
    data = path.read_bytes()
    if len(data) != expected_bytes:
        raise InputError(
            f"{path.name} : taille {len(data)} différente du manifeste ({expected_bytes})"
        )
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha:
        raise InputError(f"{path.name} : empreinte SHA-256 différente du manifeste")
    return data


def parse_catory1(text: str, has_damage: bool, label: str) -> tuple[list[list[float]], list[list[int]], list[tuple[float, float, list[list[float]]]]]:
    """Analyse stricte du format CATORY 1 (ui/bridge/run.py)."""
    if "\r" in text:
        raise InputError(f"{label} : retours chariot CR interdits")
    raw_lines = text.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines = raw_lines[:-1]
    try:
        lines = iter(raw_lines)
        if next(lines) != "CATORY 1":
            raise InputError(f"{label} : en-tête CATORY 1 attendu")

        def read_count(tag: str) -> int:
            parts = next(lines).split(" ")
            if len(parts) != 2 or parts[0] != tag:
                raise InputError(f"{label} : section {tag} attendue")
            count = int(parts[1])
            if not (0 < count <= 50000):
                raise InputError(f"{label} : effectif {tag} invalide ({count})")
            return count

        def read_numbers(n: int) -> list[float]:
            parts = next(lines).split(" ")
            if len(parts) != n:
                raise InputError(f"{label} : {n} nombres attendus")
            vals = [float(v) for v in parts]
            if not all(math.isfinite(v) for v in vals):
                raise InputError(f"{label} : valeur non finie")
            return vals

        nodes = [read_numbers(2) for _ in range(read_count("NODES"))]
        cells = []
        for _ in range(read_count("CELLS")):
            parts = next(lines).split(" ")
            if len(parts) != 3:
                raise InputError(f"{label} : cellule à 3 sommets attendue")
            cell = [int(v) for v in parts]
            if not all(0 <= idx < len(nodes) for idx in cell) or len(set(cell)) != 3:
                raise InputError(f"{label} : indices de cellule invalides")
            cells.append(cell)

        frames = []
        for _ in range(read_count("FRAMES")):
            parts = next(lines).split(" ")
            if len(parts) != 3 or parts[0] != "FRAME":
                raise InputError(f"{label} : en-tête FRAME attendu")
            load = float(parts[1])
            force = float(parts[2])
            if not (math.isfinite(load) and math.isfinite(force)):
                raise InputError(f"{label} : charge ou force non finie")
            values = [read_numbers(3) for _ in nodes]
            if has_damage:
                if not all(0.0 <= d <= 1.0 for _, _, d in values):
                    raise InputError(f"{label} : endommagement hors [0, 1]")
            else:
                if not all(d == -1.0 for _, _, d in values):
                    raise InputError(f"{label} : sentinelle -1 attendue hors AT2")
            frames.append((load, force, values))

        if next(lines) != "END":
            raise InputError(f"{label} : marqueur END attendu")
        extra = next(lines, None)
        if extra is not None:
            raise InputError(f"{label} : contenu inattendu après END")
        return nodes, cells, frames
    except (StopIteration, ValueError) as error:
        raise InputError(f"{label} illisible : {error}") from error


def match_tolerance(a_disp: float, b_disps: list[float]) -> float:
    """Tolérance absolue commune en µm : 8 * eps_f64 * max(1, |uA|, max(|uB|))."""
    scale = max(1.0, abs(a_disp), max(abs(val) for val in b_disps))
    return MATCH_ULP_FACTOR * FLOAT64_EPS * scale


def match_step(a_disp: float, b_disps: list[float]) -> int | None:
    """Appariement A->B selon la convention commune à 3 volets (sans extrapolation)."""
    if not b_disps:
        raise InputError("aucune frame disponible dans B")
    tol = match_tolerance(a_disp, b_disps)
    b_min = min(b_disps)
    b_max = max(b_disps)
    if a_disp < b_min - tol or a_disp > b_max + tol:
        return None
    dists = [abs(val - a_disp) for val in b_disps]
    min_dist = min(dists)
    candidates = [idx for idx, dist in enumerate(dists) if dist <= min_dist + tol]
    return min(candidates, key=lambda idx: (b_disps[idx], idx))


def match_step_historical(a_disp: float, b_disps: list[float]) -> int | None:
    """Appariement des exports historiques, sans la marge de tolérance ultérieure.

    Le contrat historique ne promet aucune tolérance flottante : bornes
    strictes [min(B), max(B)] et choix du plus proche par
    (distance, déplacement B, indice). Ne pas appliquer la convention
    actuelle à un export qui ne la déclare pas.
    """
    if not b_disps:
        raise InputError("aucune frame disponible dans B")
    b_min = min(b_disps)
    b_max = max(b_disps)
    if a_disp < b_min or a_disp > b_max:
        return None
    return min(
        range(len(b_disps)),
        key=lambda idx: (abs(b_disps[idx] - a_disp), b_disps[idx], idx),
    )


def _signed_stats(vals_a: list[float], vals_b: list[float]) -> tuple[float, float, float, int]:
    deltas = [0.0 if (b - a) == 0.0 else (b - a) for a, b in zip(vals_a, vals_b, strict=True)]
    lo = min(deltas)
    hi = max(deltas)
    peak_idx = 0
    peak_val = deltas[0]
    peak_abs = abs(peak_val)
    for idx in range(1, len(deltas)):
        cur = deltas[idx]
        if abs(cur) > peak_abs:
            peak_abs = abs(cur)
            peak_val = cur
            peak_idx = idx
    return lo, hi, peak_val, peak_idx


def _strict_json_equal(got: object, want: object) -> bool:
    """Égalité JSON stricte, sans confusion bool/int ni clés supplémentaires."""
    if isinstance(want, bool):
        return isinstance(got, bool) and got is want
    if type(want) is int:
        return type(got) is int and got == want
    if isinstance(want, float):
        return isinstance(got, (int, float)) and not isinstance(got, bool) and got == want
    if isinstance(want, str):
        return type(got) is str and got == want
    if want is None:
        return got is None
    if isinstance(want, list):
        return (
            type(got) is list
            and len(got) == len(want)
            and all(_strict_json_equal(g, w) for g, w in zip(got, want, strict=True))
        )
    if isinstance(want, dict):
        return (
            type(got) is dict
            and set(got) == set(want)
            and all(_strict_json_equal(got[key], want[key]) for key in want)
        )
    return type(got) is type(want) and got == want


def _check_exact_keys(obj: object, keys: set[str], label: str) -> None:
    if not isinstance(obj, dict):
        raise InputError(f"manifest.json : section {label} absente ou invalide")
    unknown = sorted(set(obj) - keys)
    missing = sorted(keys - set(obj))
    if unknown or missing:
        details = []
        if unknown:
            details.append("clés inconnues " + ", ".join(unknown))
        if missing:
            details.append("clés manquantes " + ", ".join(missing))
        raise InputError(f"manifest.json : {label} non conforme ({'; '.join(details)})")


def _require_plain_int(value: object, label: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise InputError(f"manifest.json : {label} doit être un entier")
    if minimum is not None and value < minimum:
        raise InputError(f"manifest.json : {label} doit être >= {minimum}")
    return value


def _require_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"manifest.json : {label} doit être un nombre")
    number = float(value)
    if not math.isfinite(number):
        raise InputError(f"manifest.json : {label} doit être fini")
    return number


def _validate_manifest_contract(manifest: dict) -> str:
    """Valide le contrat complet courant OU le contrat historique cohérent.

    Rejette les clés inconnues, les valeurs fausses ou altérées et tout schéma
    hybride mélangeant les deux générations de contrôles et de règles.
    """
    checks = manifest.get("checks")
    rules = manifest.get("comparison_rules")
    if not isinstance(checks, dict):
        raise InputError("contrôles du manifeste absents ou invalides")
    if not isinstance(rules, dict):
        raise InputError("règles de comparaison du manifeste absentes ou invalides")

    historical_check_keys = set(HISTORICAL_CHECKS)
    current_check_keys = set(CURRENT_CHECKS)
    historical_rule_keys = set(HISTORICAL_RULES)
    current_rule_keys = set(CURRENT_RULES)

    def variant(obj: dict, current: dict, historical: dict,
                current_keys: set[str], historical_keys: set[str],
                label: str) -> str:
        if _strict_json_equal(obj, current):
            return "current"
        if _strict_json_equal(obj, historical):
            return "historical"
        known = current_keys | historical_keys
        unknown = sorted(set(obj) - known)
        missing = sorted((current_keys & historical_keys) - set(obj))
        if unknown:
            raise InputError(f"{label} : clés inconnues {', '.join(unknown)}")
        if missing:
            raise InputError(f"{label} : clés manquantes {', '.join(missing)}")
        raise InputError(f"{label} : valeurs non conformes au contrat")

    checks_variant = variant(
        checks, CURRENT_CHECKS, HISTORICAL_CHECKS,
        current_check_keys, historical_check_keys, "contrôles du manifeste")
    rules_variant = variant(
        rules, CURRENT_RULES, HISTORICAL_RULES,
        current_rule_keys, historical_rule_keys,
        "règles de comparaison du manifeste")
    if checks_variant != rules_variant:
        raise InputError(
            "schéma hybride : contrôles et règles de comparaison de "
            "générations différentes")
    return checks_variant


def _close(got: float, want: float, label: str) -> None:
    if not (math.isfinite(got) and math.isfinite(want)):
        raise InputError(f"concordance CSV ({label}) : valeur non finie")
    # Le sérialiseur écrit des décimaux qui relisent exactement le même
    # flottant : toute altération, même minime, doit être refusée.
    if got != want:
        raise InputError(f"concordance CSV ({label}) : {got!r} != {want!r}")


def _parse_csv_float(cell: str, label: str) -> float:
    if not cell:
        raise InputError(f"concordance CSV ({label}) : valeur manquante")
    try:
        val = float(cell)
    except ValueError as error:
        raise InputError(f"concordance CSV ({label}) : nombre invalide {cell!r}") from error
    if not math.isfinite(val):
        raise InputError(f"concordance CSV ({label}) : valeur non finie")
    return val


def _parse_csv_int(cell: str, label: str) -> int:
    if not cell or not re.match(r"^[0-9]+$", cell):
        raise InputError(f"concordance CSV ({label}) : entier attendu, reçu {cell!r}")
    return int(cell)


def load_and_verify(input_dir: Path) -> dict:
    """Charge et vérifie intégralement un dossier produit par ui/compare/run.py."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise InputError(f"dossier d'entrée introuvable : {input_dir}")
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise InputError(f"manifest.json absent dans {input_dir}")
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InputError(f"manifest.json illisible : {error}") from error
    if not isinstance(manifest, dict):
        raise InputError("manifest.json : objet JSON attendu")

    _check_exact_keys(manifest, MANIFEST_KEYS, "manifeste")
    if not _strict_json_equal(manifest.get("format"), "catory-compare-1"):
        raise InputError(f"format manifeste non supporté : {manifest.get('format')!r}")
    if not _strict_json_equal(manifest.get("schema_version"), 1):
        raise InputError(f"schema_version non supporté : {manifest.get('schema_version')!r}")
    if not _strict_json_equal(manifest.get("units"), EXPECTED_UNITS):
        raise InputError("unités du manifeste non conformes au contrat")
    contract = _validate_manifest_contract(manifest)

    example = manifest.get("example")
    params = manifest.get("parameters")
    summary = manifest.get("summary")
    outputs = manifest.get("outputs")
    binary = manifest.get("binary")
    provenance = manifest.get("provenance")
    _check_exact_keys(example, EXAMPLE_KEYS, "example")
    _check_exact_keys(params, PARAMETERS_KEYS, "parameters")
    _check_exact_keys(summary, SUMMARY_KEYS, "summary")
    _check_exact_keys(outputs, OUTPUTS_KEYS, "outputs")
    _check_exact_keys(binary, BINARY_KEYS, "binary")
    _check_exact_keys(provenance, PROVENANCE_KEYS, "provenance")

    example_id = example.get("id")
    if example_id not in ("at2-strip", "elastic-strip"):
        raise InputError(f"exemple non supporté : {example_id!r}")
    if params.get("example_id") != example_id:
        raise InputError("example_id incohérent entre parameters et example")
    has_damage = example_id == "at2-strip"
    if has_damage:
        if not isinstance(example.get("at2"), dict):
            raise InputError("paramètres AT2 absents pour at2-strip")
        _check_exact_keys(example["at2"], AT2_PARAMETER_KEYS, "example.at2")
        for key in sorted(AT2_PARAMETER_KEYS):
            if _require_number(example["at2"][key], f"example.at2.{key}") <= 0.0:
                raise InputError(f"manifest.json : example.at2.{key} doit être > 0")
    elif example.get("at2") is not None:
        raise InputError("paramètres AT2 inattendus pour elastic-strip")

    if not isinstance(example.get("title"), str) or not example["title"]:
        raise InputError("titre d'exemple invalide")
    if not _strict_json_equal(example.get("plane_stress"), True):
        raise InputError("plane_stress doit être vrai")
    expected_steps = [0.25, 0.5, 0.75, 1.0]
    if not _strict_json_equal(example.get("steps"), expected_steps):
        raise InputError("rampe steps de example non conforme")
    if not _strict_json_equal(params.get("steps"), expected_steps):
        raise InputError("rampe steps de parameters non conforme")
    for key in ("min_um", "max_um", "length_m", "height_m", "thickness_m",
                "young_pa", "poisson"):
        _require_number(example.get(key), f"example.{key}")
    for key in ("node_count", "cell_count", "nx", "ny"):
        _require_plain_int(example.get(key), f"example.{key}", minimum=1)
    if _require_number(example["min_um"], "example.min_um") <= 0.0:
        raise InputError("manifest.json : example.min_um doit être > 0")
    if _require_number(example["max_um"], "example.max_um") < _require_number(example["min_um"], "example.min_um"):
        raise InputError("manifest.json : example.max_um < example.min_um")
    for key in ("length_m", "height_m", "thickness_m", "young_pa"):
        if _require_number(example[key], f"example.{key}") <= 0.0:
            raise InputError(f"manifest.json : example.{key} doit être > 0")
    _require_number(params.get("a_um"), "parameters.a_um")
    _require_number(params.get("b_um"), "parameters.b_um")
    for key in ("a_frames", "b_frames", "matched_frames", "unavailable_frames",
                "node_count", "cell_count"):
        _require_plain_int(summary.get(key), f"summary.{key}", minimum=0)
    range_summary = summary.get("b_computed_range_um")
    if not (isinstance(range_summary, list) and len(range_summary) == 2):
        raise InputError("manifest.json : summary.b_computed_range_um invalide")
    for index, value in enumerate(range_summary):
        _require_number(value, f"summary.b_computed_range_um[{index}]")

    if binary.get("name") != "plane":
        raise InputError(f"binaire inattendu : {binary.get('name')!r}")
    if not isinstance(binary.get("path"), str) or not binary["path"]:
        raise InputError("manifest.json : binary.path invalide")
    if not isinstance(binary.get("origin"), str) or not binary["origin"]:
        raise InputError("manifest.json : binary.origin invalide")
    _require_plain_int(binary.get("bytes"), "binary.bytes", minimum=1)
    binary_sha = _check_sha256_hex(binary.get("sha256"), "binary.sha256")
    tool_sha = _check_sha256_hex(provenance.get("tool_sha256"), "provenance.tool_sha256")
    expected_provenance = {
        "tool": "ui/compare/run.py",
        "solver_module": "ui.solver",
        "bridge_module": "ui.bridge.run",
        "bridge_format": "CATORY 1",
        "solver_binary": "plane",
    }
    for key, expected_value in expected_provenance.items():
        if not _strict_json_equal(provenance.get(key), expected_value):
            raise InputError(f"manifest.json : provenance.{key} non conforme")

    # Vérification stricte des empreintes SHA-256 et tailles des 3 fichiers de sortie.
    _check_exact_keys(outputs["a.txt"], TEXT_OUTPUT_KEYS, "outputs.a.txt")
    _check_exact_keys(outputs["b.txt"], TEXT_OUTPUT_KEYS, "outputs.b.txt")
    _check_exact_keys(outputs["comparison.csv"], CSV_OUTPUT_KEYS, "outputs.comparison.csv")
    raw_files: dict[str, bytes] = {}
    file_hashes: dict[str, str] = {}
    for fname in ("a.txt", "b.txt", "comparison.csv"):
        entry = outputs[fname]
        expected_format = "CATORY 1" if fname != "comparison.csv" else "csv-ascii-lf"
        if not _strict_json_equal(entry.get("format"), expected_format):
            raise InputError(f"manifest.json : format de {fname} non conforme")
        expected_sha = _check_sha256_hex(entry.get("sha256"), f"outputs.{fname}.sha256")
        expected_bytes = _require_plain_int(entry.get("bytes"), f"outputs.{fname}.bytes", minimum=1)
        if fname == "comparison.csv":
            _require_plain_int(entry.get("rows"), "outputs.comparison.csv.rows", minimum=1)
        raw_files[fname] = _check_file_hash(input_dir / fname, expected_sha, expected_bytes)
        file_hashes[fname] = expected_sha

    nodes_a, cells_a, frames_a = parse_catory1(raw_files["a.txt"].decode("ascii"), has_damage, "a.txt")
    nodes_b, cells_b, frames_b = parse_catory1(raw_files["b.txt"].decode("ascii"), has_damage, "b.txt")

    if nodes_a != nodes_b or cells_a != cells_b:
        raise InputError("maillages A et B incompatibles")
    if len(nodes_a) != example.get("node_count") or len(cells_a) != example.get("cell_count"):
        raise InputError("décompte nœuds/cellules incohérent avec manifest.json")
    if len(nodes_a) != summary.get("node_count") or len(cells_a) != summary.get("cell_count"):
        raise InputError("décompte nœuds/cellules incohérent avec summary")
    if len(frames_a) != summary.get("a_frames") or len(frames_b) != summary.get("b_frames"):
        raise InputError("nombre de frames A/B incohérent avec summary")

    b_disps = [f[0] for f in frames_b]
    b_range = [min(b_disps), max(b_disps)]
    if summary.get("b_computed_range_um") != b_range:
        raise InputError(
            f"plage B incohérente : {summary.get('b_computed_range_um')} != {b_range}"
        )
    a_um = float(params["a_um"])
    b_um = float(params["b_um"])
    _close(max(f[0] for f in frames_a), a_um, "parameters.a_um")
    _close(max(b_disps), b_um, "parameters.b_um")

    # Vérification stricte du CSV (ASCII, LF, en-tête, concordance ligne à ligne sans extrapolation).
    csv_raw = raw_files["comparison.csv"]
    if b"\r" in csv_raw:
        raise InputError("comparison.csv : retours chariot CR interdits")
    try:
        csv_text = csv_raw.decode("ascii")
    except UnicodeDecodeError as error:
        raise InputError(f"comparison.csv : non ASCII ({error})") from error
    if "%" in csv_text:
        raise InputError("comparison.csv : aucun pourcentage autorisé")

    reader = csv.DictReader(io.StringIO(csv_text, newline=""))
    if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
        raise InputError("comparison.csv : colonnes non conformes au contrat")
    csv_rows = list(reader)
    if len(csv_rows) != len(frames_a):
        raise InputError(
            f"comparison.csv : {len(csv_rows)} lignes pour {len(frames_a)} états A"
        )
    if outputs["comparison.csv"].get("rows") != len(csv_rows):
        raise InputError("comparison.csv : nombre de lignes incohérent avec manifest.json")

    verified_rows = []
    matched_count = 0
    unavailable_count = 0

    for a_idx, (row, (a_disp, a_force, a_vals)) in enumerate(zip(csv_rows, frames_a, strict=True)):
        if _parse_csv_int(row["a_frame_index"], f"ligne {a_idx}.a_frame_index") != a_idx:
            raise InputError(f"comparison.csv ligne {a_idx} : a_frame_index attendu {a_idx}")
        _close(_parse_csv_float(row["a_displacement_um"], f"ligne {a_idx}.a_displacement_um"), a_disp, f"ligne {a_idx}.a_disp")
        _close(_parse_csv_float(row["a_force_n"], f"ligne {a_idx}.a_force_n"), a_force, f"ligne {a_idx}.a_force")

        expected_b_idx = (
            match_step(a_disp, b_disps)
            if contract == "current"
            else match_step_historical(a_disp, b_disps)
        )
        if expected_b_idx is None:
            unavailable_count += 1
            if row["status"] != "out_of_b_range":
                raise InputError(
                    f"comparison.csv ligne {a_idx} : statut out_of_b_range attendu (reçu {row['status']!r})"
                )
            for col in CSV_COLUMNS[4:]:
                if row[col] != "":
                    raise InputError(
                        f"comparison.csv ligne {a_idx} : colonne {col} doit être vide hors plage B (aucune extrapolation)"
                    )
            verified_rows.append({
                "a_frame_index": a_idx,
                "a_displacement_um": a_disp,
                "a_force_n": a_force,
                "status": "out_of_b_range",
                "b_frame_index": None,
                "b_displacement_um": None,
                "b_force_n": None,
                "delta_displacement_um": None,
                "delta_force_n": None,
                "delta_ux": None,
                "delta_uy": None,
                "delta_u_norm_max_um": None,
                "delta_damage": None,
            })
        else:
            matched_count += 1
            if row["status"] != "matched":
                raise InputError(
                    f"comparison.csv ligne {a_idx} : statut matched attendu (reçu {row['status']!r})"
                )
            got_b_idx = _parse_csv_int(row["b_frame_index"], f"ligne {a_idx}.b_frame_index")
            if got_b_idx != expected_b_idx:
                raise InputError(
                    f"comparison.csv ligne {a_idx} : b_frame_index {got_b_idx} != {expected_b_idx}"
                )
            b_disp, b_force, b_vals = frames_b[expected_b_idx]
            _close(_parse_csv_float(row["b_displacement_um"], f"ligne {a_idx}.b_displacement_um"), b_disp, f"ligne {a_idx}.b_disp")
            _close(_parse_csv_float(row["b_force_n"], f"ligne {a_idx}.b_force_n"), b_force, f"ligne {a_idx}.b_force")
            d_disp = 0.0 if (b_disp - a_disp) == 0.0 else (b_disp - a_disp)
            d_force = 0.0 if (b_force - a_force) == 0.0 else (b_force - a_force)
            _close(_parse_csv_float(row["delta_displacement_um"], f"ligne {a_idx}.delta_displacement_um"), d_disp, f"ligne {a_idx}.d_disp")
            _close(_parse_csv_float(row["delta_force_n"], f"ligne {a_idx}.delta_force_n"), d_force, f"ligne {a_idx}.d_force")

            ux_stats = _signed_stats([v[0] for v in a_vals], [v[0] for v in b_vals])
            uy_stats = _signed_stats([v[1] for v in a_vals], [v[1] for v in b_vals])
            u_norm_max = max(
                math.hypot(bv[0] - av[0], bv[1] - av[1])
                for av, bv in zip(a_vals, b_vals, strict=True)
            )
            _close(_parse_csv_float(row["delta_ux_min_um"], f"ligne {a_idx}.delta_ux_min_um"), ux_stats[0], f"ligne {a_idx}.ux_min")
            _close(_parse_csv_float(row["delta_ux_max_um"], f"ligne {a_idx}.delta_ux_max_um"), ux_stats[1], f"ligne {a_idx}.ux_max")
            _close(_parse_csv_float(row["delta_ux_max_abs_signed_um"], f"ligne {a_idx}.delta_ux_max_abs_signed_um"), ux_stats[2], f"ligne {a_idx}.ux_peak")
            if _parse_csv_int(row["delta_ux_max_abs_node"], f"ligne {a_idx}.delta_ux_max_abs_node") != ux_stats[3]:
                raise InputError(f"comparison.csv ligne {a_idx} : delta_ux_max_abs_node incohérent")

            _close(_parse_csv_float(row["delta_uy_min_um"], f"ligne {a_idx}.delta_uy_min_um"), uy_stats[0], f"ligne {a_idx}.uy_min")
            _close(_parse_csv_float(row["delta_uy_max_um"], f"ligne {a_idx}.delta_uy_max_um"), uy_stats[1], f"ligne {a_idx}.uy_max")
            _close(_parse_csv_float(row["delta_uy_max_abs_signed_um"], f"ligne {a_idx}.delta_uy_max_abs_signed_um"), uy_stats[2], f"ligne {a_idx}.uy_peak")
            if _parse_csv_int(row["delta_uy_max_abs_node"], f"ligne {a_idx}.delta_uy_max_abs_node") != uy_stats[3]:
                raise InputError(f"comparison.csv ligne {a_idx} : delta_uy_max_abs_node incohérent")

            _close(_parse_csv_float(row["delta_u_norm_max_um"], f"ligne {a_idx}.delta_u_norm_max_um"), u_norm_max, f"ligne {a_idx}.u_norm")

            dmg_stats = None
            if has_damage:
                dmg_stats = _signed_stats([v[2] for v in a_vals], [v[2] for v in b_vals])
                _close(_parse_csv_float(row["delta_damage_min"], f"ligne {a_idx}.delta_damage_min"), dmg_stats[0], f"ligne {a_idx}.d_min")
                _close(_parse_csv_float(row["delta_damage_max"], f"ligne {a_idx}.delta_damage_max"), dmg_stats[1], f"ligne {a_idx}.d_max")
                _close(_parse_csv_float(row["delta_damage_max_abs_signed"], f"ligne {a_idx}.delta_damage_max_abs_signed"), dmg_stats[2], f"ligne {a_idx}.d_peak")
                if _parse_csv_int(row["delta_damage_max_abs_node"], f"ligne {a_idx}.delta_damage_max_abs_node") != dmg_stats[3]:
                    raise InputError(f"comparison.csv ligne {a_idx} : delta_damage_max_abs_node incohérent")
            else:
                for col in ("delta_damage_min", "delta_damage_max", "delta_damage_max_abs_signed", "delta_damage_max_abs_node"):
                    if row[col] != "":
                        raise InputError(f"comparison.csv ligne {a_idx} : colonne {col} doit être vide hors AT2")

            verified_rows.append({
                "a_frame_index": a_idx,
                "a_displacement_um": a_disp,
                "a_force_n": a_force,
                "status": "matched",
                "b_frame_index": expected_b_idx,
                "b_displacement_um": b_disp,
                "b_force_n": b_force,
                "delta_displacement_um": d_disp,
                "delta_force_n": d_force,
                "delta_ux": {"min_um": ux_stats[0], "max_um": ux_stats[1], "max_abs_signed_um": ux_stats[2], "node": ux_stats[3]},
                "delta_uy": {"min_um": uy_stats[0], "max_um": uy_stats[1], "max_abs_signed_um": uy_stats[2], "node": uy_stats[3]},
                "delta_u_norm_max_um": u_norm_max,
                "delta_damage": None if dmg_stats is None else {
                    "min": dmg_stats[0], "max": dmg_stats[1], "max_abs_signed": dmg_stats[2], "node": dmg_stats[3]
                },
            })

    if matched_count != summary.get("matched_frames") or unavailable_count != summary.get("unavailable_frames"):
        raise InputError("décomptes matched/unavailable incohérents avec manifest.json")

    return {
        "manifest": manifest,
        "manifest_contract": contract,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "file_hashes": file_hashes,
        "binary_sha256": binary_sha,
        "tool_sha256": tool_sha,
        "has_damage": has_damage,
        "nodes": nodes_a,
        "cells": cells_a,
        "frames_a": frames_a,
        "frames_b": frames_b,
        "rows": verified_rows,
        "b_range_um": b_range,
    }


class Mesh:
    def __init__(self) -> None:
        self.p: list[tuple[float, float, float]] = []
        self.c: list[tuple[float, float, float]] = []
        self.i: list[int] = []

    def add(self, points, colours, triangles) -> None:
        base = len(self.p)
        self.p.extend(points)
        self.c.extend(colours)
        self.i.extend(base + v for t in triangles for v in t)

    def quad_xy(self, x0: float, y0: float, x1: float, y1: float, z: float, rgb: tuple[float, float, float]) -> None:
        self.add(
            [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)],
            [rgb, rgb, rgb, rgb],
            [(0, 1, 2), (0, 2, 3)],
        )

    def segment_xy(self, a: tuple[float, float], b: tuple[float, float], half_width: float, z: float, rgb: tuple[float, float, float]) -> None:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length == 0.0:
            return
        nx = -dy / length * half_width
        ny = dx / length * half_width
        self.add(
            [
                (a[0] + nx, a[1] + ny, z),
                (b[0] + nx, b[1] + ny, z),
                (b[0] - nx, b[1] - ny, z),
                (a[0] - nx, a[1] - ny, z),
            ],
            [rgb, rgb, rgb, rgb],
            [(0, 1, 2), (0, 2, 3)],
        )

    def marker_square(self, cx: float, cy: float, half: float, z: float, rgb: tuple[float, float, float]) -> None:
        self.quad_xy(cx - half, cy - half, cx + half, cy + half, z, rgb)

    def marker_ring(self, cx: float, cy: float, outer: float, thickness: float, z: float, rgb: tuple[float, float, float]) -> None:
        self.quad_xy(cx - outer, cy + outer - thickness, cx + outer, cy + outer, z, rgb)
        self.quad_xy(cx - outer, cy - outer, cx + outer, cy - outer + thickness, z, rgb)
        self.quad_xy(cx - outer, cy - outer, cx - outer + thickness, cy + outer, z, rgb)
        self.quad_xy(cx + outer - thickness, cy - outer, cx + outer, cy + outer, z, rgb)


def write_glb(meshes: dict[str, Mesh], extras: dict) -> bytes:
    """Écrit un GLB 2.0 (un nœud par maillage, POSITION/NORMAL/COLOR_0)."""
    blob, views, accessors, out_meshes, nodes = bytearray(), [], [], [], []

    def accessor(fmt, rows, ctype, kind, target, bounds=False):
        offset = len(blob)
        for row in rows:
            blob.extend(struct.pack("<" + fmt, *row))
        views.append({
            "buffer": 0, "byteOffset": offset, "byteLength": len(blob) - offset, "target": target
        })
        item = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(rows), "type": kind}
        if bounds:
            stored = [struct.unpack("<3f", struct.pack("<3f", *r)) for r in rows]
            item["min"] = [min(r[k] for r in stored) for k in range(3)]
            item["max"] = [max(r[k] for r in stored) for k in range(3)]
        accessors.append(item)
        return len(accessors) - 1

    for name, mesh in meshes.items():
        p, n, c = [], [], []
        for t in range(0, len(mesh.i), 3):
            a, b, d = (mesh.p[v] for v in mesh.i[t:t + 3])
            u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
            w = (d[0] - a[0], d[1] - a[1], d[2] - a[2])
            normal = (
                u[1] * w[2] - u[2] * w[1],
                u[2] * w[0] - u[0] * w[2],
                u[0] * w[1] - u[1] * w[0],
            )
            length = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
            if length == 0.0:
                raise InputError(f"triangle dégénéré dans {name}")
            unit_n = (normal[0] / length, normal[1] / length, normal[2] / length)
            for v in mesh.i[t:t + 3]:
                p.append(mesh.p[v])
                n.append(unit_n)
                c.append(mesh.c[v])
        attributes = {
            "POSITION": accessor("3f", p, 5126, "VEC3", 34962, bounds=True),
            "NORMAL": accessor("3f", n, 5126, "VEC3", 34962),
            "COLOR_0": accessor("3f", c, 5126, "VEC3", 34962),
        }
        indices = accessor("I", [(k,) for k in range(len(p))], 5125, "SCALAR", 34963)
        out_meshes.append({
            "primitives": [{"attributes": attributes, "indices": indices, "material": 0, "mode": 4}]
        })
        nodes.append({"name": name, "mesh": len(out_meshes) - 1})

    document = {
        "asset": {"version": "2.0", "generator": "catory ui/bloodshot/compare", "extras": extras},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": out_meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
        "materials": [{
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1, 1, 1, 1],
                "metallicFactor": 0,
                "roughnessFactor": 1,
            },
        }],
    }
    head = json.dumps(document, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    head += b" " * (-len(head) % 4)
    blob += b"\0" * (-len(blob) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob))
        + struct.pack("<I4s", len(head), b"JSON") + head
        + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob)
    )


def fr(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def fr_g(value: float) -> str:
    return f"{value:g}".replace(".", ",").replace("e-0", "e-").replace("e+0", "e+")


def fr_signed_delta(value: float, unit: str = "") -> str:
    """Formate un écart signé B - A sans masquer les petits écarts numériques."""
    suffix = f" {unit}" if unit else ""
    if value == 0.0:
        return f"0{suffix}"
    sign = "+" if value > 0.0 else "-"
    mag = abs(value)
    if mag >= 1e-3 and mag < 1e5:
        body = f"{mag:.4g}".replace(".", ",")
    else:
        body = f"{mag:.3e}".replace(".", ",").replace("e-0", "e-").replace("e+0", "e+")
    return f"{sign}{body}{suffix}"


def fr_norm(value: float, unit: str = "") -> str:
    """Formate une norme non négative sans signe '+'."""
    suffix = f" {unit}" if unit else ""
    if value == 0.0:
        return f"0{suffix}"
    mag = abs(value)
    if 1e-3 <= mag < 1e5:
        body = f"{mag:.4g}".replace(".", ",")
    else:
        body = f"{mag:.3e}".replace(".", ",").replace("e-0", "e-").replace("e+0", "e+")
    return f"{body}{suffix}"


def fr_force(force_n: float, use_mn: bool) -> str:
    if use_mn:
        return f"{fr(force_n * 1000.0, 3)} mN"
    return f"{fr(force_n / 1000.0, 2)} kN"


def anchor(point: tuple[float, float, float], dx: float, dy: float, size: float, text: str) -> str:
    return f"A {point[0]:.5f} {point[1]:.5f} {point[2]:.5f} {dx:g} {dy:g} {size:g} {text}"


def _add_colorbar(mesh: Mesh, center: tuple[float, float, float], width: float, height: float, steps: int = 64) -> None:
    cx, cy, cz = center
    for s in range(steps + 1):
        x = cx - width * 0.5 + width * s / steps
        rgb = colour(s / steps, 1.0)
        mesh.add([(x, cy - height * 0.5, cz), (x, cy + height * 0.5, cz)], [rgb, rgb], [])
    base = len(mesh.p) - 2 * (steps + 1)
    for s in range(steps):
        a = base + 2 * s
        mesh.i.extend([a, a + 2, a + 3, a, a + 3, a + 1])


def _add_outline(mesh: Mesh, ox: float, oy: float, width: float, height: float, z: float) -> None:
    c = [(ox, oy), (ox + width, oy), (ox + width, oy + height), (ox, oy + height)]
    for i in range(4):
        mesh.segment_xy(c[i], c[(i + 1) % 4], 0.0018, z, EDGE_RGB)


def _field_values(values: list[list[float]], has_damage: bool) -> list[float]:
    if has_damage:
        return [d for _, _, d in values]
    return [math.hypot(ux, uy) for ux, uy, _ in values]


def _build_field_mesh(
    nodes: list[list[float]],
    cells: list[list[int]],
    values: list[list[float]],
    ox: float,
    oy: float,
    amplification: float,
    has_damage: bool,
    scale_max: float,
) -> Mesh:
    mesh = Mesh()
    scalars = _field_values(values, has_damage)
    points = [
        (
            ox + (x + amplification * ux / 1000.0) / 1000.0,
            oy + (y + amplification * uy / 1000.0) / 1000.0,
            0.0,
        )
        for (x, y), (ux, uy, _) in zip(nodes, values, strict=True)
    ]
    colours = [colour(v, scale_max) for v in scalars]
    mesh.add(points, colours, cells)
    return mesh


def build(input_dir: Path, amplification: float = DEFAULT_AMPLIFICATION) -> tuple[bytes, str, dict]:
    if not (math.isfinite(amplification) and amplification > 0.0):
        raise InputError(f"amplification invalide : {amplification}")
    data = load_and_verify(input_dir)
    manifest = data["manifest"]
    example = manifest["example"]
    params = manifest["parameters"]
    has_damage = data["has_damage"]
    nodes = data["nodes"]
    cells = data["cells"]
    frames_a = data["frames_a"]
    frames_b = data["frames_b"]
    rows = data["rows"]
    b_min_um, b_max_um = data["b_range_um"]

    width_m = max(x for x, _ in nodes) / 1000.0
    height_m = max(y for _, y in nodes) / 1000.0

    # Échelle commune A et B sur l'ensemble des états calculés.
    if has_damage:
        scale_max = 1.0
        scale_label = "endommagement d (sans unité, échelle commune A et B)"
        scale_max_text = "1"
    else:
        all_u = [
            v
            for frame in (*frames_a, *frames_b)
            for v in _field_values(frame[2], False)
        ]
        scale_max = max(all_u)
        scale_label = "|u| nodal (µm, échelle commune A et B)"
        scale_max_text = f"{fr(scale_max, 1)} µm"

    # Bornes des courbes F(u) superposées (valeurs réelles A et B uniquement).
    all_u_curve = [f[0] for f in frames_a] + [f[0] for f in frames_b]
    all_f_curve = [f[1] for f in frames_a] + [f[1] for f in frames_b]
    u_plot_max = max(all_u_curve)
    f_plot_max = max(all_f_curve)
    if not (u_plot_max > 0.0 and f_plot_max > 0.0):
        raise InputError("courbes F(u) dégénérées")
    use_mn = f_plot_max < 1.0

    x0, y0, x1, y1 = PLOT_BOX
    pw = x1 - x0
    ph = y1 - y0

    def plot_pt(u_um: float, f_n: float) -> tuple[float, float]:
        return (x0 + pw * (u_um / u_plot_max), y0 + ph * (f_n / f_plot_max))

    meshes: dict[str, Mesh] = {}

    # Cadre commun : contours A/B, barre d'échelle 0,1 m, barre de couleurs viridis, courbes F(u).
    frame_mesh = Mesh()
    _add_outline(frame_mesh, FIELD_A_ORIGIN[0], FIELD_A_ORIGIN[1], width_m, height_m, 0.004)
    _add_outline(frame_mesh, FIELD_B_ORIGIN[0], FIELD_B_ORIGIN[1], width_m, height_m, 0.004)
    # Barre d'échelle géométrique 0,1 m au-dessus de A à droite.
    frame_mesh.segment_xy((0.90, 0.422), (1.00, 0.422), 0.0022, 0.004, EDGE_RGB)
    # Échelle de couleurs commune A/B.
    _add_colorbar(frame_mesh, COLORBAR_CENTER, COLORBAR_WIDTH, COLORBAR_HEIGHT)

    # Boîte du graphique F(u) superposé.
    frame_mesh.segment_xy((x0, y0), (x1, y0), 0.0020, 0.002, EDGE_RGB)
    frame_mesh.segment_xy((x0, y0), (x0, y1), 0.0020, 0.002, EDGE_RGB)
    frame_mesh.segment_xy((x0, y1), (x1, y1), 0.0010, 0.001, GRID_RGB)
    frame_mesh.segment_xy((x1, y0), (x1, y1), 0.0010, 0.001, GRID_RGB)

    # Ligne verticale marquant max(B) : limite explicite de la plage calculée de B.
    x_b_max = x0 + pw * (b_max_um / u_plot_max)
    for k in range(10):
        sy0 = y0 + ph * (k / 10.0)
        sy1 = y0 + ph * ((k + 0.55) / 10.0)
        frame_mesh.segment_xy((x_b_max, sy0), (x_b_max, sy1), 0.0014, 0.002, LIMIT_RGB)

    # Courbe A (bleu) : segments reliant les points calculés + marqueurs carrés.
    pts_a = [plot_pt(f[0], f[1]) for f in frames_a]
    for p0, p1 in zip(pts_a, pts_a[1:]):
        frame_mesh.segment_xy(p0, p1, 0.0032, 0.004, CURVE_A_RGB)
    for px, py in pts_a:
        frame_mesh.marker_square(px, py, 0.0075, 0.005, CURVE_A_RGB)

    # Courbe B (vermillon) : légèrement devant en Z pour rester lisible là où A et B coïncident.
    pts_b = [plot_pt(f[0], f[1]) for f in frames_b]
    for p0, p1 in zip(pts_b, pts_b[1:]):
        frame_mesh.segment_xy(p0, p1, 0.0024, 0.007, CURVE_B_RGB)
    for px, py in pts_b:
        frame_mesh.marker_square(px, py, 0.0055, 0.008, CURVE_B_RGB)

    # Pastilles de légende courbes A et B au-dessus du graphique.
    frame_mesh.quad_xy(x0, y1 + 0.015, x0 + 0.045, y1 + 0.025, 0.005, CURVE_A_RGB)
    frame_mesh.quad_xy(x0 + 0.34, y1 + 0.015, x0 + 0.385, y1 + 0.025, 0.005, CURVE_B_RGB)
    meshes["compare:frame"] = frame_mesh

    # Motif géométrique pour B hors plage (croix sobre dans le contour, aucun champ inventé).
    unavail_mesh = Mesh()
    unavail_mesh.segment_xy(
        (FIELD_B_ORIGIN[0], FIELD_B_ORIGIN[1]),
        (FIELD_B_ORIGIN[0] + width_m, FIELD_B_ORIGIN[1] + height_m),
        0.0018, 0.003, UNAVAIL_RGB,
    )
    unavail_mesh.segment_xy(
        (FIELD_B_ORIGIN[0], FIELD_B_ORIGIN[1] + height_m),
        (FIELD_B_ORIGIN[0] + width_m, FIELD_B_ORIGIN[1]),
        0.0018, 0.003, UNAVAIL_RGB,
    )
    meshes["field_b:out_of_range"] = unavail_mesh

    # Maillages des états A, des états B appariés et des marqueurs courants sur la courbe.
    for a_idx, (_, _, a_vals) in enumerate(frames_a):
        meshes[f"field_a:{a_idx}"] = _build_field_mesh(
            nodes, cells, a_vals, FIELD_A_ORIGIN[0], FIELD_A_ORIGIN[1],
            amplification, has_damage, scale_max,
        )
    matched_b_indices = sorted({r["b_frame_index"] for r in rows if r["b_frame_index"] is not None})
    for b_idx in matched_b_indices:
        _, _, b_vals = frames_b[b_idx]
        meshes[f"field_b:{b_idx}"] = _build_field_mesh(
            nodes, cells, b_vals, FIELD_B_ORIGIN[0], FIELD_B_ORIGIN[1],
            amplification, has_damage, scale_max,
        )

    for r in rows:
        a_idx = r["a_frame_index"]
        hl = Mesh()
        ax, ay = pts_a[a_idx]
        hl.marker_ring(ax, ay, 0.016, 0.0035, 0.011, HIGHLIGHT_RGB)
        if r["b_frame_index"] is not None:
            bx, by = pts_b[r["b_frame_index"]]
            if math.hypot(bx - ax, by - ay) > 0.003:
                hl.marker_ring(bx, by, 0.014, 0.0030, 0.012, CURVE_B_RGB)
        meshes[f"cursor:{a_idx}"] = hl

    # Construction du plan texte (STEP / N / T / A).
    a_nom = fr_g(float(params["a_um"]))
    b_nom = fr_g(float(params["b_um"]))
    example_id = example["id"]
    if has_damage:
        at2 = example["at2"]
        subtitle = (
            f"solveur Blood plane ({example_id}), {example['cell_count']} triangles, {example['node_count']} nœuds, "
            f"{fr_g(example['length_m'] * 1000)} × {fr_g(example['height_m'] * 1000)} mm, "
            f"E = {fr_g(example['young_pa'])} Pa, nu = {fr_g(example['poisson'])}, "
            f"ép. {fr_g(example['thickness_m'] * 1000)} mm, Gc = {fr_g(at2['gc_j_m2'])} J/m², "
            f"l_c = {fr_g(at2['internal_length_m'] * 1000)} mm, eta = {fr_g(at2['residual_eta'])}"
        )
    else:
        subtitle = (
            f"solveur Blood plane ({example_id}), {example['cell_count']} triangles, {example['node_count']} nœuds, "
            f"{fr_g(example['length_m'] * 1000)} × {fr_g(example['height_m'] * 1000)} mm, "
            f"E = {fr_g(example['young_pa'] / 1e9)} GPa, nu = {fr_g(example['poisson'])}, "
            f"ép. {fr_g(example['thickness_m'] * 1000)} mm (contraintes planes)"
        )

    provenance_line = (
        f"Provenance : ui/compare/run.py ({data['tool_sha256'][:8]}) · plane ({data['binary_sha256'][:8]}) · "
        f"a.txt ({data['file_hashes']['a.txt'][:8]}) · b.txt ({data['file_hashes']['b.txt'][:8]}) · "
        f"comparison.csv ({data['file_hashes']['comparison.csv'][:8]})"
    )
    rules_line = (
        f"Règles CSV : appariement A→B au plus proche u imposé, plage B [{fr_g(b_min_um)} ; {fr_g(b_max_um)}] µm, "
        "écarts signés B − A, sans pourcentage, aucune extrapolation."
    )
    limits_line = (
        f"Limites : maillage grossier ({example['cell_count']} triangles, sans estimation d'erreur de discrétisation), "
        f"échelle viridis commune rendue avec les champs, déplacements amplifiés ×{fr_g(amplification)}."
    )
    film_line = "Caméra fixe, coupes franches (1 s/état, 60 ips), aucune interpolation ni donnée inventée."

    f_unit = "mN" if use_mn else "kN"
    f_max_label = fr(f_plot_max * 1000.0, 2) if use_mn else fr(f_plot_max / 1000.0, 1)

    steps: list[list[str]] = []
    shown_steps: list[dict] = []
    total = len(rows)

    for r in rows:
        a_idx = r["a_frame_index"]
        a_disp = r["a_displacement_um"]
        a_force = r["a_force_n"]
        a_scalars = _field_values(frames_a[a_idx][2], has_damage)
        matched = r["status"] == "matched"

        visible_nodes = ["N compare:frame", f"N field_a:{a_idx}", f"N cursor:{a_idx}"]
        if matched:
            b_idx = r["b_frame_index"]
            b_disp = r["b_displacement_um"]
            b_force = r["b_force_n"]
            b_scalars = _field_values(frames_b[b_idx][2], has_damage)
            visible_nodes.append(f"N field_b:{b_idx}")
            badge = f"état A {a_idx + 1}/{total} · apparié (B {b_idx + 1}/{len(frames_b)})"
            disp_line = (
                f"A ({a_nom} µm) : u_A = {fr(a_disp, 1)} µm (pas {a_idx}) · F_A = {fr_force(a_force, use_mn)}"
                f"    |    B ({b_nom} µm) : u_B = {fr(b_disp, 1)} µm (pas {b_idx}) · F_B = {fr_force(b_force, use_mn)}"
            )
            if has_damage:
                b_field_title = (
                    f"B : u_B = {fr(b_disp, 1)} µm (pas {b_idx}) — d ∈ [{fr(min(b_scalars), 4)} ; {fr(max(b_scalars), 4)}]"
                )
            else:
                b_field_title = (
                    f"B : u_B = {fr(b_disp, 1)} µm (pas {b_idx}) — |u| max = {fr(max(b_scalars), 2)} µm"
                )
            delta_lines = [
                "T 560 310 12 Écarts signés B − A (CSV, sans pourcentage)",
                f"T 560 330 11 Δu = u_B − u_A : {fr_signed_delta(r['delta_displacement_um'], 'µm')}  (A {a_idx} ↔ B {b_idx})",
                f"T 560 348 11 ΔF = F_B − F_A : {fr_signed_delta(r['delta_force_n'], 'N')}",
                f"T 560 366 11 Δux max |·| : {fr_signed_delta(r['delta_ux']['max_abs_signed_um'], 'µm')} (nœud {r['delta_ux']['node']})",
                f"T 560 384 11 Δuy max |·| : {fr_signed_delta(r['delta_uy']['max_abs_signed_um'], 'µm')} (nœud {r['delta_uy']['node']})",
                f"T 560 402 11 max |Δu| nodal : {fr_norm(r['delta_u_norm_max_um'], 'µm')}",
            ]
            if has_damage:
                dd = r["delta_damage"]
                delta_lines.append(
                    f"T 560 420 11 Δd max |·| : {fr_signed_delta(dd['max_abs_signed'])} (nœud {dd['node']})"
                )
            b_center_labels = []
        else:
            visible_nodes.append("N field_b:out_of_range")
            badge = f"état A {a_idx + 1}/{total} · HORS PLAGE B"
            disp_line = (
                f"A ({a_nom} µm) : u_A = {fr(a_disp, 1)} µm (pas {a_idx}) · F_A = {fr_force(a_force, use_mn)}"
                f"    |    B ({b_nom} µm) : HORS PLAGE [{fr_g(b_min_um)} ; {fr_g(b_max_um)}] µm (aucune extrapolation)"
            )
            b_field_title = f"B : HORS PLAGE CALCULÉE [{fr_g(b_min_um)} ; {fr_g(b_max_um)}] µm — aucune extrapolation"
            delta_lines = [
                "T 560 310 12 Écarts signés B − A (CSV, sans pourcentage)",
                "T 560 330 11 Statut CSV : out_of_b_range",
                f"T 560 348 11 u_A = {fr(a_disp, 1)} µm hors plage B [{fr_g(b_min_um)} ; {fr_g(b_max_um)}] µm",
                "T 560 366 11 Écarts B − A : indisponibles (aucune extrapolation)",
                "T 560 384 11 Colonnes B et Δ vides dans comparison.csv",
            ]
            b_center_labels = [
                anchor(
                    (FIELD_B_ORIGIN[0] + width_m * 0.5, FIELD_B_ORIGIN[1] + height_m * 0.5, 0.005),
                    -108, -7, 12, f"B non calculé pour u_A = {fr(a_disp, 1)} µm",
                )
            ]

        if has_damage:
            a_field_title = (
                f"A : u_A = {fr(a_disp, 1)} µm (pas {a_idx}) — d ∈ [{fr(min(a_scalars), 4)} ; {fr(max(a_scalars), 4)}]"
            )
        else:
            a_field_title = (
                f"A : u_A = {fr(a_disp, 1)} µm (pas {a_idx}) — |u| max = {fr(max(a_scalars), 2)} µm"
            )

        step_lines = visible_nodes + [
            f"T 28 18 16 Comparaison A/B — {example['title']} ({a_nom} µm vs {b_nom} µm)",
            f"T 756 20 11 {badge}",
            f"T 28 42 10 {subtitle}",
            f"T 28 60 12 {disp_line}",
            # Titres ancrés des champs A et B et barre d'échelle géométrique
            anchor((FIELD_A_ORIGIN[0], FIELD_A_ORIGIN[1] + height_m, 0.005), 0, -20, 11, a_field_title),
            anchor((0.95, 0.422, 0.005), -14, -18, 10, "0,1 m"),
            anchor((FIELD_B_ORIGIN[0], FIELD_B_ORIGIN[1] + height_m, 0.005), 0, -20, 11, b_field_title),
            *b_center_labels,
            # Barre de couleurs commune
            anchor((COLORBAR_CENTER[0], COLORBAR_CENTER[1] + COLORBAR_HEIGHT * 0.5, 0.005), -125, -18, 11, scale_label),
            anchor((COLORBAR_CENTER[0] - COLORBAR_WIDTH * 0.5, COLORBAR_CENTER[1], 0.005), -14, -6, 11, "0"),
            anchor((COLORBAR_CENTER[0] + COLORBAR_WIDTH * 0.5, COLORBAR_CENTER[1], 0.005), 8, -6, 11, scale_max_text),
            # Graphique F(u) superposé
            anchor((x0, y1 + 0.036, 0.005), 0, -18, 12, "Courbes F(u) superposées (A et B)"),
            anchor((x0 + 0.052, y1 + 0.020, 0.005), 0, -6, 10, f"A ({a_nom} µm)"),
            anchor((x0 + 0.392, y1 + 0.020, 0.005), 0, -6, 10, f"B ({b_nom} µm)"),
            anchor((x0, y1, 0.005), -44, -6, 10, f"{f_max_label}"),
            anchor((x0, y0, 0.005), -16, -6, 10, "0"),
            anchor((x0, y0 + ph * 0.5, 0.005), -46, -6, 10, f"F ({f_unit})"),
            anchor((x0, y0, 0.005), -4, 8, 10, "0"),
            anchor((x_b_max, y0, 0.005), -20, 8, 10, f"max B {fr_g(b_max_um)}"),
            anchor((x1, y0, 0.005), -26, 8, 10, f"{fr_g(u_plot_max)} µm"),
            *delta_lines,
            f"T 28 456 9.5 {provenance_line}",
            f"T 28 473 9.5 {rules_line}",
            f"T 28 490 9.5 {limits_line}",
            f"T 28 507 9.5 {film_line}",
        ]
        steps.append(step_lines)
        shown_steps.append({
            "a_frame_index": a_idx,
            "a_displacement_um": a_disp,
            "a_force_n": a_force,
            "status": r["status"],
            "b_frame_index": r["b_frame_index"],
            "b_displacement_um": r["b_displacement_um"],
            "b_force_n": r["b_force_n"],
            "delta_displacement_um": r["delta_displacement_um"],
            "delta_force_n": r["delta_force_n"],
            "delta_u_norm_max_um": r["delta_u_norm_max_um"],
            "delta_damage_max_abs_signed": None if r["delta_damage"] is None else r["delta_damage"]["max_abs_signed"],
            "visible_nodes": [line[2:] for line in visible_nodes],
        })

    camera = "C " + " ".join(str(v) for v in (*TARGET, *BACK, DISTANCE, FOV_DEG)) + "\n"
    plan = camera + "".join("STEP\n" + "\n".join(s) + "\n" for s in steps)

    extras = {
        "format": "catory-bloodshot-compare-1",
        "example_id": example_id,
        "amplification": amplification,
        "units": manifest["units"],
        "colour": {"map": "viridis", "field": "damage" if has_damage else "u_norm_um", "range": [0.0, scale_max]},
        "sources_sha256": {
            "manifest.json": data["manifest_sha256"],
            **data["file_hashes"],
            "plane_binary": data["binary_sha256"],
            "compare_tool": data["tool_sha256"],
        },
        "no_extrapolation": True,
        "no_percentages": True,
    }
    scene = write_glb(meshes, extras)
    decode_glb(scene)

    out_manifest = {
        "format": "catory-bloodshot-compare-1",
        "example_id": example_id,
        "parameters": params,
        "units": manifest["units"],
        "comparison_rules": manifest["comparison_rules"],
        "amplification": amplification,
        "shared_colour_scale": {
            "map": "viridis",
            "field": "damage" if has_damage else "u_norm_um",
            "min": 0.0,
            "max": scale_max,
        },
        "b_computed_range_um": data["b_range_um"],
        "sources_sha256": extras["sources_sha256"],
        "scene_sha256": hashlib.sha256(scene).hexdigest(),
        "scene_bytes": len(scene),
        "plan_sha256": hashlib.sha256(plan.encode("utf-8")).hexdigest(),
        "meshes": list(meshes),
        "steps": shown_steps,
        "limits": [
            f"Maillage grossier ({example['cell_count']} triangles, {example['node_count']} nœuds), sans estimation d'erreur de discrétisation.",
            f"Comparaison limitée aux pas calculés ; hors plage B [{fr_g(b_min_um)} ; {fr_g(b_max_um)}] µm, aucune extrapolation.",
            "Aucun pourcentage n'est calculé ni affiché.",
            f"Couleurs rendues avec l'échelle viridis commune ; déplacements amplifiés ×{fr_g(amplification)}.",
            "Coupes franches (1 s/état, 60 ips), aucune interpolation temporelle.",
        ],
    }
    return scene, plan, out_manifest


def _resolve_input_output(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.dataset and args.input:
        raise InputError("spécifier --dataset ou --input, pas les deux")
    if args.dataset:
        if args.dataset not in DATASETS:
            raise InputError(f"dataset inconnu : {args.dataset!r} (attendu : {', '.join(sorted(DATASETS))})")
        rel_in, rel_out = DATASETS[args.dataset]
        input_dir = ROOT / rel_in
        output_dir = args.output or (ROOT / rel_out)
        return input_dir, output_dir
    if args.input:
        input_dir = Path(args.input)
        output_dir = args.output or (ROOT / "ui/bloodshot/out/compare" / input_dir.name)
        return input_dir, output_dir
    raise InputError("--dataset ou --input requis")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), help="export prêt ui/compare/out/<nom>")
    parser.add_argument("--input", type=Path, help="dossier produit par ui/compare/run.py")
    parser.add_argument("--output", type=Path, help="dossier de sortie (défaut : ui/bloodshot/out/compare/<nom>)")
    parser.add_argument("--amplification", type=float, default=DEFAULT_AMPLIFICATION, help="facteur d'amplification des déplacements")
    args = parser.parse_args(argv)
    try:
        input_dir, output_dir = _resolve_input_output(args)
        scene, plan, out_manifest = build(input_dir, amplification=args.amplification)
    except (OSError, ValueError, KeyError) as error:
        print(f"préparation compare impossible : {error}", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scene.glb").write_bytes(scene)
    (output_dir / "plan.txt").write_text(plan, encoding="utf-8")
    (output_dir / "manifest.json").write_text(
        json.dumps(out_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"ok : {len(out_manifest['steps'])} états ({out_manifest['example_id']}), scene.glb {len(scene)} octets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
