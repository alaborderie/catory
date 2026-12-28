"""Validated bridge between the local HTTP API and real Catory solves.

Every call validates the example id and load, takes the shared heavy-computing
lock `/tmp/catory-heavy.lock` without waiting (a busy lock is refused at once,
never queued), runs the real Python Catory front end against the Blood `plane`
binary and checks the complete answer. Any failure raises before a response body
is built, so no partial result is ever returned.
"""

import errno
import fcntl
import math
from pathlib import Path

from . import examples

import catory  # noqa: E402  (path prepared by ui.examples)

DEFAULT_HEAVY_LOCK = "/tmp/catory-heavy.lock"
HEAVY_LOCK = Path(DEFAULT_HEAVY_LOCK)
MAX_FRAMES = 16
MAX_NODES = 50000
HEAVY_TIMEOUT_S = 60.0


class SolveRejected(ValueError):
    """Invalid request payload or value (HTTP 400)."""


class SolverUnavailable(RuntimeError):
    """The Blood solver binary is missing (HTTP 503)."""


class SolverBusy(RuntimeError):
    """The shared heavy-computing lock is already held (HTTP 503, no queue)."""


class SolverNonConvergent(RuntimeError):
    """The solver failed, timed out or did not reach a usable state (HTTP 422)."""


class InvalidOutput(RuntimeError):
    """The computed result failed structural checks (HTTP 500)."""


def _finite_number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SolveRejected(f"{name} doit être un nombre")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise SolveRejected(f"{name} doit être un nombre fini") from None
    if not math.isfinite(number):
        raise SolveRejected(f"{name} doit être un nombre fini")
    if minimum is not None and number < minimum:
        raise SolveRejected(f"{name} doit être supérieur ou égal à {minimum:g}")
    if maximum is not None and number > maximum:
        raise SolveRejected(f"{name} doit être inférieur ou égal à {maximum:g}")
    return number


def validate_request(payload):
    """Validate a decoded POST /api/solve object. Returns (id, load_um)."""
    if not isinstance(payload, dict):
        raise SolveRejected("le corps JSON doit être un objet")
    expected = {"id", "load_um"}
    keys = set(payload)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        parts = []
        if missing:
            parts.append("champs manquants : " + ", ".join(missing))
        if extra:
            parts.append("champs inconnus : " + ", ".join(extra))
        raise SolveRejected("; ".join(parts))
    example_id = payload["id"]
    if not isinstance(example_id, str):
        raise SolveRejected("id doit être une chaîne de caractères")
    try:
        spec = examples.definition(example_id)
    except KeyError:
        raise SolveRejected(f"exemple inconnu : {example_id!r}") from None
    load = _finite_number(
        payload["load_um"], "load_um", spec["min_um"], spec["max_um"])
    return example_id, load


def _check_frame(frame, node_count, frame_index, elastic):
    if not isinstance(frame, dict):
        raise InvalidOutput(f"frame {frame_index} invalide")
    expected = {"displacement_um", "force_n", "u_um", "damage"}
    if set(frame) != expected:
        raise InvalidOutput(f"frame {frame_index} : champs inattendus")
    for name in ("displacement_um", "force_n"):
        value = frame[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidOutput(f"frame {frame_index} : {name} non numérique")
        if not math.isfinite(value) or value < 0.0:
            raise InvalidOutput(f"frame {frame_index} : {name} invalide")
    u_um = frame["u_um"]
    if not isinstance(u_um, list) or len(u_um) != node_count:
        raise InvalidOutput(f"frame {frame_index} : u_um de mauvaise taille")
    for pair in u_um:
        if not isinstance(pair, list) or len(pair) != 2:
            raise InvalidOutput(f"frame {frame_index} : déplacement nodal invalide")
        for value in pair:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidOutput(f"frame {frame_index} : déplacement non numérique")
            if not math.isfinite(value):
                raise InvalidOutput(f"frame {frame_index} : déplacement non fini")
    damage = frame["damage"]
    if elastic:
        if damage is not None:
            raise InvalidOutput(f"frame {frame_index} : damage doit être null")
        return
    if not isinstance(damage, list) or len(damage) != node_count:
        raise InvalidOutput(f"frame {frame_index} : damage de mauvaise taille")
    for value in damage:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidOutput(f"frame {frame_index} : damage non numérique")
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise InvalidOutput(f"frame {frame_index} : damage hors de [0, 1]")


def validate_result(example_id, result):
    """Check that a result has the exact contract shape and bounded size."""
    if not isinstance(result, dict) or set(result) != {"frames"}:
        raise InvalidOutput("résultat sans liste frames")
    frames = result["frames"]
    if not isinstance(frames, list) or not frames:
        raise InvalidOutput("résultat sans frame")
    if len(frames) > MAX_FRAMES:
        raise InvalidOutput("trop de frames")
    _mesh, nodes, _cells = examples.geometry(example_id)
    node_count = len(nodes)
    if node_count > MAX_NODES:
        raise InvalidOutput("maillage trop grand")
    elastic = example_id == examples.ELASTIC_ID
    for index, frame in enumerate(frames):
        _check_frame(frame, node_count, index, elastic)
    return result


def _run_locked(example_id, load_um, binary, timeout):
    """Hold the shared heavy lock around the real solver execution."""
    try:
        HEAVY_LOCK.parent.mkdir(parents=True, exist_ok=True)
        handle = open(HEAVY_LOCK, "a+", encoding="utf-8")
    except OSError as error:
        raise SolverUnavailable(
            f"verrou partagé inaccessible : {error}") from error
    with handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                raise SolverBusy(
                    "calcul déjà en cours : le verrou partagé est occupé, "
                    "réessayez plus tard") from None
            raise SolverUnavailable(
                f"verrou partagé inaccessible : {error}") from error
        try:
            return examples.solve_example(
                example_id, load_um, binary=binary, timeout=timeout)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def solve(example_id, load_um, *, binary=None, timeout=HEAVY_TIMEOUT_S):
    """Validate and execute one real solve, mapping errors to API classes."""
    if example_id not in (examples.ELASTIC_ID, examples.DAMAGE_ID):
        raise SolveRejected(f"exemple inconnu : {example_id!r}")
    spec = examples.definition(example_id)
    try:
        load = examples.check_load(example_id, load_um)
    except ValueError as error:
        raise SolveRejected(str(error)) from error
    if not (spec["min_um"] <= load <= spec["max_um"]):
        raise SolveRejected("load_um hors bornes")
    try:
        result = _run_locked(example_id, load, binary, timeout)
    except catory.BinaryNotFoundError as error:
        raise SolverUnavailable(
            "solveur Blood plane introuvable ou inexécutable") from error
    except catory.SolverError as error:
        raise SolverNonConvergent(
            f"non convergence du solveur : {error}") from error
    except catory.CatoryError as error:
        raise SolverNonConvergent(
            f"calcul impossible : {error}") from error
    except (OSError, ValueError, KeyError) as error:
        raise SolverNonConvergent(
            f"calcul impossible : {type(error).__name__}: {error}") from error
    return validate_result(example_id, result)
