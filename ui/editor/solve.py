"""Calcul Blood `plane` pour l'éditeur CLI et contrat CATORY-EDITOR-RESULT 1.

Un maillage Q4 passe par `ui/editor/q4_solve.py` (solveur Python `catory.q4`,
résultat `CATORY-EDITOR-RESULT 4`), sous le même verrou et le même préflight.
Pour les T3, le module ne réimplémente aucune mécanique : il valide le modèle
JSON de l'éditeur, adapte les unités SI et l'indexation 0-based à l'API Python
`catory.PlaneModel`, prend le verrou partagé `/tmp/catory-heavy.lock`, exécute
le préflight mémoire hôte + ancêtres cgroup v2 sous ce verrou, lance le vrai
solveur Blood `plane`, valide strictement le résultat et l'écrit atomiquement.
Le descripteur verrouillé est transmis au solveur (`pass_fds`) pendant toute
sa vie : même si le pont meurt brutalement, le verrou reste tenu jusqu'à la
sortie du solveur, sans nouvelle prise ni libération prématurée.

Aucune option de contournement du verrou, du préflight ou du solveur n'est
exposée en production.
"""

from __future__ import annotations

from contextlib import contextmanager
import errno
import fcntl
import math
import os
from pathlib import Path
import re
import stat
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import catory  # noqa: E402

from .model import EditorError, EditorModel, OutputError, _atomic_write  # noqa: E402

RESULT_FORMAT_VERSION = 1
RESULT_HEADER = f"CATORY-EDITOR-RESULT {RESULT_FORMAT_VERSION}"
RESULT_HEADER_V2 = "CATORY-EDITOR-RESULT 2"
RESULT_HEADER_V3 = "CATORY-EDITOR-RESULT 3"
# Maillages Q4 : le résultat nomme le moteur qui a calculé.
RESULT_HEADER_V4 = "CATORY-EDITOR-RESULT 4"
Q4_ENGINE = "catory.q4"

DEFAULT_HEAVY_LOCK = "/tmp/catory-heavy.lock"
LOCK_PATH = Path(DEFAULT_HEAVY_LOCK)
MEMINFO_PATH = Path("/proc/meminfo")
PROC_CGROUP_PATH = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")

# Bornes prudentes pour un calcul interactif de l'éditeur CLI : même plafond
# que l'application Blood (20 000 nœuds, 4 000 triangles), sans hériter des
# limites massives du solveur de production.
MAX_INTERACTIVE_NODES = 20_000
MAX_INTERACTIVE_TRIANGLES = 4_000
MAX_MODEL_BYTES = 64 * 1024 * 1024
MAX_RESULT_BYTES = 64 * 1024 * 1024
MAX_FACTOR_TEXT = 1024
SOLVE_TIMEOUT_S = 180.0

MIN_NORMAL = sys.float_info.min

# Cohérence von Mises en contraintes planes. La sortie Blood imprime au moins
# 12 chiffres significatifs (exigence vérifiée par tests/bar_checks.py), soit
# une erreur relative d'arrondi d'au plus 5e-12 par composante. La forme
# quadratique définie positive sxx² - sxx syy + syy² + 3 sxy² amplifie ces
# perturbations d'au plus ~2,5, plus l'arrondi du jeton von Mises lui-même :
# 1e-10 laisse une marge prudente sans accepter une valeur incohérente.
VON_MISES_REL_TOL = 1e-10

# Préflight conservateur : au moins 4 Gio, et davantage si le modèle interactif
# devait dépasser cette empreinte (même formule prudente que perf/phase5).
PREFLIGHT_MIN_BYTES = 4 * 1024 ** 3
MEMORY_BASE_BYTES = 16 * 1024 ** 2
MEMORY_PER_DOF_BYTES = 2048
MEMORY_SAFETY_FACTOR = 2.0
MEMORY_RESERVE_BYTES = 2 * 1024 ** 3

_FACTOR_RE = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_UINT_RE = re.compile(r"[0-9]+")


class SolveError(EditorError):
    """Erreur du pont de calcul de l'éditeur."""


class InputError(SolveError):
    """Arguments, facteur ou modèle refusés avant le solveur."""


class PreflightError(SolveError):
    """Préflight mémoire hôte/cgroups insuffisant ou illisible."""


class LockError(SolveError):
    """Verrou partagé occupé ou inaccessible."""


class ResultError(SolveError):
    """Résultat du solveur non conforme au contrat CATORY-EDITOR-RESULT."""


# --------------------------------------------------------------- arguments


def parse_factor(text):
    """Analyse FACTOR : décimal ASCII fini, normal, supérieur ou égal à 0."""
    if not isinstance(text, str):
        raise InputError("FACTOR doit être un texte décimal")
    if len(text) > MAX_FACTOR_TEXT:
        raise InputError(
            f"FACTOR trop long (maximum {MAX_FACTOR_TEXT} caractères)")
    if not _FACTOR_RE.fullmatch(text):
        raise InputError(
            f"FACTOR invalide : {text!r} (nombre décimal ASCII attendu)")
    mantissa = re.split(r"[eE]", text, maxsplit=1)[0]
    if not any("1" <= character <= "9" for character in mantissa):
        return 0.0
    try:
        value = float(text)
    except (OverflowError, ValueError):
        raise InputError("FACTOR doit être un nombre fini") from None
    if not math.isfinite(value):
        raise InputError("FACTOR doit être un nombre fini")
    if value < 0.0:
        raise InputError("FACTOR doit être supérieur ou égal à 0")
    if value == 0.0 or abs(value) < MIN_NORMAL:
        raise InputError(
            "FACTOR non nul hors plage normale binary64 "
            f"({text!r}, seuil 2.2250738585072014e-308)")
    return value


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


def _refuse_path_collision(first_label, first, second_label, second):
    if _same_target(first, second):
        raise OutputError(
            f"collision de chemins : {first_label} {str(first)!r} et "
            f"{second_label} {str(second)!r} désignent le même fichier")


def _check_paths(model_path, result_path):
    _refuse_path_collision(
        "modèle source", model_path, "sortie résultat", result_path)
    _refuse_path_collision(
        "sortie résultat", result_path, "verrou partagé", LOCK_PATH)
    raw = os.fspath(result_path)
    path = Path(result_path)
    if not raw or not path.name or raw.endswith(os.sep):
        raise OutputError(f"chemin de sortie invalide : {raw!r}")
    try:
        if path.exists() and path.is_dir():
            raise OutputError(f"la cible est un répertoire : {path}")
    except OSError as error:
        raise OutputError(
            f"chemin de sortie inaccessible : {error}") from None


def check_interactive_size(model):
    """Refuse les maillages trop grands pour un calcul interactif."""
    if len(model.nodes) > MAX_INTERACTIVE_NODES:
        raise InputError(
            f"modèle trop grand pour l'éditeur interactif : "
            f"{len(model.nodes)} nœuds (maximum {MAX_INTERACTIVE_NODES})")
    if len(model.cells) > MAX_INTERACTIVE_TRIANGLES:
        raise InputError(
            f"modèle trop grand pour l'éditeur interactif : "
            f"{len(model.cells)} {model.cell_noun}s "
            f"(maximum {MAX_INTERACTIVE_TRIANGLES})")


def load_model(path):
    """Charge strictement un modèle JSON régulier, borné et résolvable."""
    path = Path(path)
    try:
        info = path.stat()
    except OSError as error:
        raise InputError(
            f"impossible de lire le modèle {path} : {error}") from None
    if not stat.S_ISREG(info.st_mode):
        raise InputError(f"le modèle doit être un fichier régulier : {path}")
    if info.st_size > MAX_MODEL_BYTES:
        raise InputError(
            f"modèle trop volumineux : {info.st_size} octets "
            f"(maximum {MAX_MODEL_BYTES})")
    model = EditorModel.load(path)
    check_interactive_size(model)
    if not model.constraints:
        raise InputError(
            "au moins un déplacement imposé est requis pour un calcul")
    return model


def _scaled_value(value, factor, label):
    if value == 0.0 or factor == 0.0:
        return 0.0
    product = value * factor
    if not math.isfinite(product):
        raise InputError(
            f"{label} : débordement après multiplication par FACTOR")
    if product == 0.0 or abs(product) < MIN_NORMAL:
        raise InputError(
            f"{label} : sous-flux après multiplication par FACTOR")
    if product == 0.0:
        return 0.0
    return product


def scaled_loads(model, factor):
    """Retourne contraintes et charges mises à l'échelle par FACTOR."""
    constraints = []
    for item in model.constraints:
        value = _scaled_value(
            item.value_m, factor,
            f"déplacement imposé ({item.node}, {item.axis})")
        constraints.append((item.node, item.axis, value))
    forces = []
    totals = {}
    for item in model.resolved_forces():
        value = _scaled_value(
            item.value_N, factor,
            f"charge ({item.node}, {item.axis})")
        forces.append((item.node, item.axis, value))
        totals.setdefault((item.node, item.axis), []).append(value)
    for (node, axis), values in totals.items():
        try:
            total = math.fsum(values)
        except OverflowError:
            raise InputError(
                f"somme des charges en ({node}, {axis}) : débordement après "
                "multiplication par FACTOR") from None
        if not math.isfinite(total):
            raise InputError(
                f"somme des charges en ({node}, {axis}) non finie après "
                "multiplication par FACTOR")
    return constraints, forces


# ------------------------------------------------------------------ verrou


@contextmanager
def heavy_lock():
    """Prend une seule fois le verrou partagé, sans attente ni suppression.

    Le descripteur verrouillé est fourni par le contexte afin d'être transmis
    au solveur (`pass_fds`). Le verrou n'est jamais relâché explicitement :
    fermer le descripteur du parent ne libère le verrou que lorsque le
    solveur enfant a lui aussi terminé (fermeture de son descripteur hérité).
    """
    path = Path(LOCK_PATH)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a+", encoding="utf-8")
    except OSError as error:
        raise LockError(f"verrou partagé inaccessible : {error}") from error
    with handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN,
                               errno.EWOULDBLOCK):
                raise LockError(
                    "calcul déjà en cours : le verrou partagé est occupé "
                    f"({path})") from None
            raise LockError(
                f"verrou partagé inaccessible : {error}") from error
        yield handle.fileno()


# --------------------------------------------------------------- préflight


def parse_meminfo(text):
    """Retourne (MemTotal, MemAvailable) en octets depuis /proc/meminfo."""
    wanted = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        if key not in ("MemTotal", "MemAvailable"):
            continue
        if key in wanted:
            raise PreflightError(f"/proc/meminfo : clé {key} en double")
        fields = rest.split()
        if len(fields) < 2 or fields[1] != "kB":
            raise PreflightError(f"/proc/meminfo {key} n'est pas en kB")
        token = fields[0]
        if not _UINT_RE.fullmatch(token):
            raise PreflightError(f"/proc/meminfo {key} n'est pas un entier")
        value = int(token)
        if value <= 0:
            raise PreflightError(f"/proc/meminfo {key} n'est pas positif")
        wanted[key] = value * 1024
    for key in ("MemTotal", "MemAvailable"):
        if key not in wanted:
            raise PreflightError(f"/proc/meminfo ne contient pas {key}")
    if wanted["MemAvailable"] > wanted["MemTotal"]:
        raise PreflightError(
            "/proc/meminfo MemAvailable dépasse MemTotal")
    return wanted["MemTotal"], wanted["MemAvailable"]


def parse_proc_cgroup(text):
    """Retourne le chemin unifié cgroup v2 depuis /proc/self/cgroup."""
    unified = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            unified.append(parts[2].strip())
    if len(unified) != 1:
        raise PreflightError(
            "une seule entrée cgroup v2 unifiée est attendue dans "
            f"/proc/self/cgroup, {len(unified)} trouvée(s)")
    path = unified[0]
    if not path.startswith("/"):
        raise PreflightError("chemin cgroup v2 non absolu")
    parts = [part for part in path.split("/") if part]
    if any(part in (".", "..") for part in parts):
        raise PreflightError(
            "chemin cgroup v2 contenant un composant relatif")
    return "/" + "/".join(parts) if parts else "/"


def _cgroup_chain(cgroup_root, relative_path):
    root = Path(cgroup_root)
    if not (root / "cgroup.controllers").is_file():
        raise PreflightError(
            "montage cgroup v2 non vérifié : cgroup.controllers absent")
    node = root if relative_path == "/" else root / relative_path.lstrip("/")
    try:
        resolved_root = root.resolve()
        resolved_node = node.resolve()
    except OSError as error:
        raise PreflightError("chemin cgroup v2 non résolvable") from error
    if resolved_node != resolved_root and resolved_root not in resolved_node.parents:
        raise PreflightError(
            "chemin cgroup v2 hors de la hiérarchie montée")
    if not resolved_node.is_dir():
        raise PreflightError("répertoire cgroup v2 courant absent")
    chain = []
    current = resolved_node
    while True:
        chain.append(current)
        if current == resolved_root:
            break
        current = current.parent
    return resolved_root, chain


def _parse_cgroup_uint(text, label, *, allow_max=False):
    token = text.strip()
    if allow_max and token == "max":
        return None
    if not _UINT_RE.fullmatch(token):
        raise PreflightError(f"{label} invalide : {token!r}")
    return int(token)


def read_cgroup_memory(cgroup_root, relative_path):
    """Parcourt tous les ancêtres cgroup v2, y compris la racine montée."""
    root, chain = _cgroup_chain(cgroup_root, relative_path)
    levels = []
    candidates = []
    mount_root_interface = False
    for index, node in enumerate(chain):
        is_root = node == root
        texts = {}
        missing = []
        for name in ("memory.max", "memory.high", "memory.current"):
            try:
                texts[name] = (node / name).read_text()
            except FileNotFoundError:
                missing.append(name)
            except OSError as error:
                raise PreflightError(
                    f"interface mémoire cgroup illisible au niveau {index}"
                ) from error
        if missing:
            if is_root and len(missing) == 3:
                continue
            raise PreflightError(
                f"interface mémoire cgroup partielle ou absente au niveau "
                f"{index} : {', '.join(missing)}")
        if is_root:
            mount_root_interface = True
        max_bytes = _parse_cgroup_uint(
            texts["memory.max"], f"memory.max au niveau {index}",
            allow_max=True)
        high_bytes = _parse_cgroup_uint(
            texts["memory.high"], f"memory.high au niveau {index}",
            allow_max=True)
        current_bytes = _parse_cgroup_uint(
            texts["memory.current"], f"memory.current au niveau {index}")
        headroom_max = None if max_bytes is None else max_bytes - current_bytes
        headroom_high = (
            None if high_bytes is None else high_bytes - current_bytes)
        if headroom_max is not None:
            candidates.append((headroom_max, index, "memory.max"))
        if headroom_high is not None:
            candidates.append((headroom_high, index, "memory.high"))
        levels.append({
            "level": index,
            "memory_max_bytes": max_bytes,
            "memory_high_bytes": high_bytes,
            "memory_current_bytes": current_bytes,
            "headroom_max_bytes": headroom_max,
            "headroom_high_bytes": headroom_high,
        })
    if candidates:
        headroom, limiting_level, limiting_field = min(candidates)
        limiting = {
            "level": limiting_level,
            "field": limiting_field,
            "headroom_bytes": headroom,
        }
    else:
        headroom = None
        limiting = None
    return {
        "cgroup_v2_verified": True,
        "levels": levels,
        "mount_root_memory_interface": mount_root_interface,
        "effective_headroom_bytes": headroom,
        "limiting_constraint": limiting,
        "finite_limit_present": bool(candidates),
        "swap_excluded": True,
    }


def estimate_peak_bytes(model):
    """Estimation conservatrice de l'empreinte pic du modèle interactif."""
    dofs = 2 * len(model.nodes)
    return MEMORY_BASE_BYTES + MEMORY_PER_DOF_BYTES * dofs


def required_memory_bytes(model):
    """Mémoire requise : au moins 4 Gio, plus si l'estimation l'exige."""
    estimate = estimate_peak_bytes(model)
    required = int(math.ceil(estimate * MEMORY_SAFETY_FACTOR)) + MEMORY_RESERVE_BYTES
    return max(PREFLIGHT_MIN_BYTES, required)


def preflight_memory(required_bytes, *, meminfo_text=None,
                     proc_cgroup_text=None, cgroup_root=None):
    """Préflight strict hôte + tous les ancêtres cgroup v2, swap ignoré."""
    if (isinstance(required_bytes, bool)
            or not isinstance(required_bytes, int)
            or required_bytes <= 0):
        raise PreflightError("mémoire requise invalide")
    if meminfo_text is None:
        try:
            meminfo_text = MEMINFO_PATH.read_text()
        except OSError as error:
            raise PreflightError(
                "impossible de lire /proc/meminfo") from error
    host_total, host_available = parse_meminfo(meminfo_text)
    if proc_cgroup_text is None:
        try:
            proc_cgroup_text = PROC_CGROUP_PATH.read_text()
        except OSError as error:
            raise PreflightError(
                "impossible de lire /proc/self/cgroup") from error
    cgroup_path = parse_proc_cgroup(proc_cgroup_text)
    root = CGROUP_ROOT if cgroup_root is None else cgroup_root
    cgroup = read_cgroup_memory(root, cgroup_path)
    available = [host_available]
    if cgroup["effective_headroom_bytes"] is not None:
        available.append(cgroup["effective_headroom_bytes"])
    effective = min(available)
    if effective < required_bytes:
        raise PreflightError(
            f"préflight mémoire refusé : {required_bytes} octets requis, "
            f"{effective} octets disponibles (hôte et ancêtres cgroups, "
            "swap exclu)")
    return {
        "host": {
            "memtotal_bytes": host_total,
            "memavailable_bytes": host_available,
        },
        "cgroup": cgroup,
        "effective_available_bytes": effective,
        "swap_excluded": True,
        "required_bytes": required_bytes,
        "margin_ok": True,
    }


# ------------------------------------------------------------------ solveur


def build_plane_model(model, constraints, forces):
    """Construit le même modèle pour le calcul et le contrôle mécanique."""
    if model.quads:
        raise SolveError("Q4 : le solveur Blood plane ne lit que des T3")
    points = [(node.x_m, node.y_m) for node in model.nodes]
    cells = [
        (triangle.n1 - 1, triangle.n2 - 1, triangle.n3 - 1)
        for triangle in model.triangles
    ]
    mesh = catory.Mesh(points, cells)
    if model.hypothesis == "axisymmetric":
        plane = catory.PlaneModel(
            mesh, model.material.E_Pa, model.material.nu, axisymmetric=True)
    else:
        plane = catory.PlaneModel(
            mesh, model.material.E_Pa, model.material.nu, model.thickness_m,
            plane_strain=(model.hypothesis == "plane_strain"))
    for item in model.material_assignments:
        group = mesh.cell_group([c - 1 for c in model.groups.cells[item.group]])
        plane.assign_material(group, catory.Material(
            young=item.material.E_Pa, poisson=item.material.nu))
    for node, axis, value in constraints:
        if axis == "x":
            plane.fix(node - 1, ux=value)
        else:
            plane.fix(node - 1, uy=value)
    for node, axis, value in forces:
        if axis == "x":
            plane.force(node - 1, fx=value)
        else:
            plane.force(node - 1, fy=value)
    return plane


def run_plane_solver(model, constraints, forces, pass_fds=()):
    """Construit le modèle catory.PlaneModel et lance le vrai Blood `plane`."""
    try:
        plane = build_plane_model(model, constraints, forces)
        result = plane.solve(timeout=SOLVE_TIMEOUT_S, pass_fds=tuple(pass_fds))
    except catory.BinaryNotFoundError as error:
        raise SolveError(
            "solveur Blood plane introuvable ou inexécutable") from error
    except catory.InputRejected as error:
        raise SolveError(
            f"modèle refusé par le solveur Blood plane : {error}") from error
    except catory.SolverError as error:
        raise SolveError(
            f"échec du solveur Blood plane : {error}") from error
    except catory.CatoryError as error:
        raise SolveError(
            "calcul Blood plane impossible ou résultat invalide : "
            f"{error}") from error
    except (OSError, ValueError, KeyError) as error:
        raise SolveError(
            "échec de l'appel au solveur Blood plane : "
            f"{type(error).__name__}: {error}") from error
    return result


# ---------------------------------------------------------------- résultat


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResultError(f"{label} doit être un nombre")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ResultError(f"{label} doit être un nombre fini") from None
    if not math.isfinite(number):
        raise ResultError(f"{label} doit être un nombre fini")
    return 0.0 if number == 0.0 else number


def _sequence(value, count, label):
    if not isinstance(value, (list, tuple)):
        raise ResultError(f"{label} doit être une liste")
    if len(value) != count:
        raise ResultError(
            f"{label} de taille {len(value)}, {count} attendu(s)")
    return value


def _pairs(value, count, label):
    rows = _sequence(value, count, label)
    cleaned = []
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ResultError(f"{label} : ligne {index} invalide")
        cleaned.append((
            _finite_number(row[0], f"{label}[{index}][0]"),
            _finite_number(row[1], f"{label}[{index}][1]"),
        ))
    return cleaned


def _triples(value, count, label):
    rows = _sequence(value, count, label)
    cleaned = []
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ResultError(f"{label} : ligne {index} invalide")
        cleaned.append((
            _finite_number(row[0], f"{label}[{index}][0]"),
            _finite_number(row[1], f"{label}[{index}][1]"),
            _finite_number(row[2], f"{label}[{index}][2]"),
        ))
    return cleaned


def validate_result(model, result):
    """Valide strictement le résultat du solveur avant toute écriture."""
    if result is None:
        raise ResultError("aucun résultat reçu du solveur")
    strain = model.hypothesis == "plane_strain"
    axisymmetric = model.hypothesis == "axisymmetric"
    quad = bool(model.quads)
    engine = getattr(result, "engine", None)
    if engine != (Q4_ENGINE if quad else None):
        raise ResultError("moteur du résultat incompatible avec le maillage")
    if getattr(result, "hypothesis", "plane_stress") != model.hypothesis:
        raise ResultError("hypothèse du résultat incompatible avec le modèle")
    extra = {}
    stress_tt = None
    if strain:
        # `catory.q4` ne fournit pas d'énergie élastique.
        if not quad:
            energy = _finite_number(getattr(result, "elastic_energy", None), "elastic_energy")
            if energy < 0.0:
                raise ResultError("énergie élastique négative")
        zz = _sequence(getattr(result, "stress_zz", None), len(model.cells), "stress_zz")
        stress_zz = [_finite_number(value, f"stress_zz[{i}]") for i, value in enumerate(zz)]
        extra = {"hypothesis": model.hypothesis, "stress_zz": stress_zz}
        if not quad:
            extra["elastic_energy"] = energy
    elif axisymmetric:
        raw_zz = getattr(result, "stress_zz", None)
        if raw_zz is not None and (
                not isinstance(raw_zz, (list, tuple)) or len(raw_zz)):
            raise ResultError(
                "contrainte szz hors plan interdite en axisymétrique")
        raw_tt = getattr(result, "stress_tt", None)
        if raw_tt is None:
            raw_tt = getattr(result, "stress_theta", None)
        if raw_tt is None:
            raw_tt = getattr(result, "s_theta", None)
        if raw_tt is None:
            raise ResultError(
                "résultat axisymétrique : contrainte circonférentielle "
                "stress_tt absente")
        tt = _sequence(raw_tt, len(model.triangles), "stress_tt")
        stress_tt = [
            _finite_number(value, f"stress_tt[{i}]")
            for i, value in enumerate(tt)
        ]
        extra = {"hypothesis": model.hypothesis, "stress_tt": stress_tt}
    try:
        iterations = result.iterations
        residual = result.residual
        displacement = result.displacement
        reaction = result.reaction
        stress = result.stress
        von_mises = result.von_mises
    except AttributeError as error:
        raise ResultError(
            f"résultat du solveur incomplet : attribut {error.name!r} "
            "absent") from None
    if (isinstance(iterations, bool) or not isinstance(iterations, int)
            or iterations < 0):
        raise ResultError("nombre d'itérations du solveur invalide")
    residual_value = _finite_number(residual, "résidu du solveur")
    if residual_value < 0.0:
        raise ResultError("résidu du solveur négatif")
    displacements = _pairs(
        displacement, len(model.nodes), "DISPLACEMENTS")
    reactions = _pairs(reaction, len(model.nodes), "REACTIONS")
    stresses = _triples(stress, len(model.cells), "STRESSES")
    vm_rows = _sequence(
        von_mises, len(model.cells), "von Mises")
    vm_values = [
        _finite_number(value, f"von Mises[{index}]")
        for index, value in enumerate(vm_rows)
    ]
    for index, ((sxx, syy, sxy), vm) in enumerate(
            zip(stresses, vm_values)):
        if vm < 0.0:
            raise ResultError(
                f"von Mises[{index}] négatif : {vm!r}")
        # Forme normalisée : les composantes sont divisées par leur maximum
        # avant élévation au carré, sans débordement intermédiaire.
        scale = max(abs(sxx), abs(syy), abs(sxy))
        if strain:
            scale = max(scale, abs(stress_zz[index]))
        elif axisymmetric:
            scale = max(scale, abs(stress_tt[index]))
        if scale == 0.0:
            expected = 0.0
        else:
            a = sxx / scale
            b = syy / scale
            c = sxy / scale
            if strain:
                z = stress_zz[index] / scale
                squared = 0.5 * ((a - b)**2 + (b - z)**2 + (z - a)**2) + 3.0 * c * c
            elif axisymmetric:
                z = stress_tt[index] / scale
                squared = 0.5 * ((a - b)**2 + (b - z)**2 + (z - a)**2) + 3.0 * c * c
            else:
                squared = a * a - a * b + b * b + 3.0 * c * c
            if not math.isfinite(squared) or (
                    not (strain or axisymmetric) and squared <= 0.0):
                raise ResultError(
                    f"contraintes du {model.cell_noun} {index} invalides "
                    "pour von Mises")
            expected = scale * math.sqrt(squared)
            if not math.isfinite(expected):
                raise ResultError(
                    f"von Mises[{index}] hors plage après contrôle de cohérence")
        tolerance = VON_MISES_REL_TOL * max(scale, abs(vm), abs(expected))
        if abs(vm - expected) > tolerance:
            if axisymmetric:
                components = "contraintes axisymétriques"
            elif strain:
                components = "contraintes 3D"
            else:
                components = "contraintes planes"
            raise ResultError(
                f"von Mises[{index}] incohérent avec les {components} : "
                f"{vm!r} au lieu de {expected!r}")
    return {
        "iterations": iterations,
        "residual": residual_value,
        "displacements": displacements,
        "reactions": reactions,
        "stresses": stresses,
        "von_mises": vm_values,
        **extra,
    }


def _number_text(value):
    return repr(0.0 if value == 0.0 else float(value))


def format_result(model, result):
    """Sérialise le résultat ASCII V1/V2/V3 (T3, `plane`) ou V4 (Q4)."""
    data = validate_result(model, result)
    strain = model.hypothesis == "plane_strain"
    axisymmetric = model.hypothesis == "axisymmetric"
    quad = bool(model.quads)
    if quad:
        lines = [RESULT_HEADER_V4, f"ENGINE {Q4_ENGINE}",
                 f"HYPOTHESIS {model.hypothesis}"]
    elif axisymmetric:
        lines = [RESULT_HEADER_V3, "HYPOTHESIS axisymmetric"]
    elif strain:
        lines = [RESULT_HEADER_V2, "HYPOTHESIS plane_strain"]
    else:
        lines = [RESULT_HEADER]
    lines.append(f"NODES {len(model.nodes)}")
    for node in model.nodes:
        lines.append(
            f"{_number_text(node.x_m)} {_number_text(node.y_m)}")
    lines.append(f"CELLS {len(model.cells)}")
    for cell in model.cells:
        lines.append(" ".join(str(node - 1) for node in cell.nodes))
    lines.append(
        f"SOLVE {data['iterations']} {_number_text(data['residual'])}")
    if strain and not quad:
        lines.append(f"ENERGY {_number_text(data['elastic_energy'])}")
    lines.append(f"DISPLACEMENTS {len(model.nodes)}")
    for ux, uy in data["displacements"]:
        lines.append(f"{_number_text(ux)} {_number_text(uy)}")
    lines.append(f"REACTIONS {len(model.nodes)}")
    for rx, ry in data["reactions"]:
        lines.append(f"{_number_text(rx)} {_number_text(ry)}")
    lines.append(f"STRESSES {len(model.cells)}")
    for index, (sxx, syy, sxy) in enumerate(data["stresses"]):
        if strain:
            third = data["stress_zz"][index]
        elif axisymmetric:
            third = data["stress_tt"][index]
        else:
            third = None
        values = ((sxx, syy, third, sxy) if third is not None
                  else (sxx, syy, sxy))
        lines.append(" ".join(map(_number_text, (*values, data["von_mises"][index]))))
    lines.append("END")
    text = "\n".join(lines) + "\n"
    try:
        payload = text.encode("ascii")
    except UnicodeEncodeError as error:
        raise ResultError(
            f"caractère non ASCII dans le résultat : {error}") from None
    if len(payload) > MAX_RESULT_BYTES:
        raise ResultError(
            f"résultat trop volumineux : {len(payload)} octets "
            f"(maximum {MAX_RESULT_BYTES})")
    return text


def _write_result(path, text):
    try:
        payload = text.encode("ascii")
    except UnicodeEncodeError as error:
        raise OutputError(
            f"caractère non ASCII dans la sortie : {error}") from error
    if len(payload) > MAX_RESULT_BYTES:
        raise OutputError(
            f"sortie trop volumineuse : {len(payload)} octets "
            f"(maximum {MAX_RESULT_BYTES})")
    _atomic_write(path, payload, OutputError)


# ------------------------------------------------------------------ commande


def solve_command(model_path, factor_text, result_path, *, bundle_path=None, role=None):
    """Point d'entrée de `solve MODEL.json FACTOR RESULT.txt`."""
    _check_paths(model_path, result_path)
    if (bundle_path is None) != (role is None):
        raise InputError("--bundle et --role doivent être fournis ensemble")
    if bundle_path is not None:
        from .provenance import (
            PROVENANCE_ROLES, _check_outputs, _result_bytes, build_bundle_bytes,
        )
        from .model import _atomic_write_many

        if role not in PROVENANCE_ROLES:
            raise InputError("rôle attendu : A, B ou single")
        _check_outputs([result_path, bundle_path], [model_path])
    factor = parse_factor(factor_text)
    model = load_model(model_path)
    model.validate_ready_for_solve()
    constraints, forces = scaled_loads(model, factor)
    if model.quads:
        from . import q4_solve

        q4_solve.check_q4_size(model)
    required = required_memory_bytes(model)
    # Verrou unique, sans double prise : préflight puis solveur sous ce verrou.
    # Le descripteur verrouillé est hérité par le solveur jusqu'à sa sortie.
    with heavy_lock() as locked_fd:
        preflight_memory(required)
        if model.quads:
            result = q4_solve.run_q4_solver(model, constraints, forces)
        else:
            result = run_plane_solver(
                model, constraints, forces, pass_fds=(locked_fd,))
    if model.quads:
        q4_solve.check_q4_balance(
            model, constraints, forces, validate_result(model, result))
    text = format_result(model, result)
    if bundle_path is None:
        _write_result(result_path, text)
    else:
        result_bytes = _result_bytes(text)
        bundle_bytes = build_bundle_bytes(model, factor_text, factor, role, text)
        _atomic_write_many([(result_path, result_bytes), (bundle_path, bundle_bytes)],
                           OutputError)
