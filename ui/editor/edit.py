"""Application atomique d'un lot JSON d'opérations en unités SI."""

import os
from pathlib import Path
import stat

from .model import (
    EditorError, EditorModel, OutputError, _atomic_write_many, _loads_strict_json,
)


EDITS_FORMAT_NAME = "catory-editor-edits"
EDITS_FORMAT_VERSION = 1
MAX_EDITS_BYTES = 64 * 1024 * 1024
MAX_EDITS_OPERATIONS = 10_000


class EditError(EditorError):
    """Lot d'opérations invalide ou incompatible avec le modèle."""


def _check_operations(operations):
    if not isinstance(operations, list) or not 1 <= len(operations) <= MAX_EDITS_OPERATIONS:
        raise EditError(
            f"operations doit être une liste de 1 à {MAX_EDITS_OPERATIONS} opérations")


def load_operations(path):
    """Charge l'enveloppe du lot. Chaque opération sera vérifiée à l'application."""
    path = Path(path)
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise EditError(f"fichier régulier attendu pour les opérations : {path}")
        if info.st_size > MAX_EDITS_BYTES:
            raise EditError("fichier d'opérations trop volumineux")
        with path.open("rb") as source:
            raw = source.read(MAX_EDITS_BYTES + 1)
    except OSError as error:
        raise EditError(f"impossible de lire les opérations {path} : {error}") from None
    if len(raw) > MAX_EDITS_BYTES:
        raise EditError("fichier d'opérations trop volumineux")
    try:
        data = _loads_strict_json(raw.decode("utf-8"))
    except UnicodeDecodeError:
        raise EditError(f"opérations non UTF-8 : {path}") from None
    except EditorError as error:
        raise EditError(f"JSON des opérations invalide : {error}") from None
    if not isinstance(data, dict) or set(data) != {"format", "version", "operations"}:
        raise EditError("lot JSON : clés attendues format, version, operations")
    if data["format"] != EDITS_FORMAT_NAME:
        raise EditError(f"format attendu : {EDITS_FORMAT_NAME}")
    if type(data["version"]) is not int or data["version"] != EDITS_FORMAT_VERSION:
        raise EditError(f"version du lot attendue : {EDITS_FORMAT_VERSION}")
    _check_operations(data["operations"])
    return data["operations"]


def _integers(values):
    return isinstance(values, list) and all(type(value) is int for value in values)


def _fields(entry, required, optional=(), nullable=()):
    keys = set(entry) - {"op"}
    if not keys.issuperset(required) or keys.difference(required, optional):
        expected = ", ".join(("op", *required))
        if optional:
            expected += " et éventuellement " + ", ".join(optional)
        raise EditError(f"clés attendues : {expected}")
    for key in sorted(keys):
        value = entry[key]
        if key in ("node", "index"):
            valid = type(value) is int
        elif key in ("E_Pa", "nu", "thickness_m", "value_m", "value_N",
                     "pressure_Pa", "fx_N_m3", "fy_N_m3", "density_kg_m3",
                     "gx_m_s2", "gy_m_s2"):
            valid = type(value) in (int, float)
        elif key in nullable and value is None:
            valid = True
        elif key in ("nodes", "cells"):
            valid = _integers(value)
        elif key == "edges":
            valid = isinstance(value, list) and all(
                _integers(edge) and len(edge) == 2 for edge in value)
        else:
            valid = isinstance(value, str)
        if not valid:
            raise EditError(f"type invalide pour {key}")


def _thermal_temperatures(raw):
    """Convertit les clés JSON textuelles d'un champ nodal en entiers."""
    if isinstance(raw, dict):
        converted = {}
        for key, value in raw.items():
            if type(key) is int:
                node = key
            elif isinstance(key, str):
                if not key or not key.isascii() or not key.isdigit():
                    raise EditError("clé de température invalide")
                try:
                    node = int(key)
                except (ValueError, OverflowError):
                    raise EditError("clé de température invalide") from None
                if str(node) != key:
                    raise EditError("clé de température invalide")
            else:
                raise EditError("clé de température invalide")
            if node in converted:
                raise EditError(f"température en double pour le nœud {node}")
            converted[node] = value
        return converted
    if isinstance(raw, bool) or raw is None or isinstance(raw, str):
        raise EditError("températures : nombre, objet ou liste attendu")
    return raw


def _apply_one(target, op, entry):
    if op == "set_material":
        _fields(entry, ("E_Pa", "nu"))
        target.set_material(entry["E_Pa"], entry["nu"])
    elif op == "set_hypothesis":
        _fields(entry, ("hypothesis",))
        target.set_hypothesis(entry["hypothesis"])
    elif op == "set_thickness":
        _fields(entry, ("thickness_m",))
        target.set_thickness(entry["thickness_m"])
    elif op == "fix":
        _fields(entry, ("node", "axis", "value_m"))
        target.fix(entry["node"], entry["axis"], entry["value_m"])
    elif op == "fix_group":
        _fields(entry, ("group", "axis", "value_m"))
        target.fix_group(entry["group"], entry["axis"], entry["value_m"])
    elif op == "remove_fix":
        _fields(entry, ("node", "axis"))
        target.remove_fix(entry["node"], entry["axis"])
    elif op == "clear_group_fixes":
        _fields(entry, ("group",), ("axis",))
        target.clear_group_fixes(entry["group"], axis=entry.get("axis"))
    elif op == "force":
        _fields(entry, ("node", "axis", "value_N"))
        target.force(entry["node"], entry["axis"], entry["value_N"])
    elif op == "force_group":
        _fields(entry, ("group", "axis", "value_N", "mode"))
        target.force_group(entry["group"], entry["axis"], entry["value_N"],
                           mode=entry["mode"])
    elif op == "remove_force":
        _fields(entry, ("index",))
        target.remove_force(entry["index"])
    elif op == "clear_node_forces":
        _fields(entry, ("node",), ("axis",))
        target.clear_node_forces(entry["node"], axis=entry.get("axis"))
    elif op == "clear_group_forces":
        _fields(entry, ("group",), ("axis",))
        target.clear_group_forces(entry["group"], axis=entry.get("axis"))
    elif op == "pressure_group":
        _fields(entry, ("group", "pressure_Pa", "unit"))
        target.pressure_group(entry["group"], entry["pressure_Pa"], unit=entry["unit"])
    elif op == "add_pressure":
        _fields(entry, ("name", "group", "pressure_Pa", "unit"))
        target.add_pressure(entry["name"], entry["group"], entry["pressure_Pa"],
                            unit=entry["unit"])
    elif op == "set_pressure":
        _fields(entry, ("name", "pressure_Pa", "unit"), ("group",))
        target.set_pressure(entry["name"], entry["pressure_Pa"],
                            group=entry.get("group"), unit=entry["unit"])
    elif op == "remove_pressure":
        _fields(entry, ("name",))
        target.remove_pressure(entry["name"])
    elif op == "add_body_force":
        _fields(entry, ("name", "fx_N_m3", "fy_N_m3"), ("group",), ("group",))
        target.add_body_force(entry["name"], entry["fx_N_m3"], entry["fy_N_m3"],
                              group=entry.get("group"))
    elif op == "set_body_force":
        _fields(entry, ("name", "fx_N_m3", "fy_N_m3"), ("group",), ("group",))
        target.set_body_force(entry["name"], entry["fx_N_m3"], entry["fy_N_m3"],
                              group=entry.get("group"))
    elif op == "remove_body_force":
        _fields(entry, ("name",))
        target.remove_body_force(entry["name"])
    elif op == "add_gravity":
        _fields(entry, ("name", "density_kg_m3"),
                ("gx_m_s2", "gy_m_s2", "group"), ("group",))
        target.add_gravity(
            entry["name"], entry["density_kg_m3"],
            gx_m_s2=entry.get("gx_m_s2", 0.0),
            gy_m_s2=entry.get("gy_m_s2", -9.81),
            group=entry.get("group"))
    elif op == "set_thermal_load":
        allowed = {"alpha_per_K", "reference_temperature_K", "temperatures",
                   "temperatures_K", "nodal_temperatures_K", "temperature_K"}
        keys = set(entry) - {"op"}
        temp_keys = keys & {"temperatures", "temperatures_K",
                            "nodal_temperatures_K", "temperature_K"}
        if (not {"alpha_per_K", "reference_temperature_K"}.issubset(keys)
                or len(temp_keys) != 1 or not keys.issubset(allowed)):
            raise EditError(
                "clés attendues : alpha_per_K, reference_temperature_K et "
                "temperatures (ou temperatures_K)")
        raw = entry[next(iter(temp_keys))]
        target.set_thermal_load(
            entry["alpha_per_K"], entry["reference_temperature_K"],
            _thermal_temperatures(raw))
    elif op == "clear_thermal_load":
        _fields(entry, ())
        target.clear_thermal_load()
    elif op == "assign_material":
        _fields(entry, ("group", "E_Pa", "nu"))
        target.assign_material(entry["group"], entry["E_Pa"], entry["nu"])
    elif op == "remove_material":
        _fields(entry, ("group",))
        target.remove_material(entry["group"])
    elif op == "add_node_group":
        _fields(entry, ("name", "nodes"))
        target.add_node_group(entry["name"], entry["nodes"])
    elif op == "add_edge_group":
        _fields(entry, ("name", "edges"))
        target.add_edge_group(entry["name"], entry["edges"])
    elif op == "add_cell_group":
        _fields(entry, ("name", "cells"))
        target.add_cell_group(entry["name"], entry["cells"])
    elif op == "rename_group":
        _fields(entry, ("old_name", "new_name"))
        target.rename_group(entry["old_name"], entry["new_name"])
    elif op == "remove_group":
        _fields(entry, ("name",))
        target.remove_group(entry["name"])
    else:
        return False
    return True


def apply_operations(model, operations):
    """Applique les opérations dans l'ordre sur une copie indépendante."""
    _check_operations(operations)
    target = EditorModel.from_dict(model.to_dict())
    for index, entry in enumerate(operations, 1):
        if not isinstance(entry, dict) or not isinstance(entry.get("op"), str):
            raise EditError(f"opération {index} : objet avec une chaîne op attendu")
        op = entry["op"]
        try:
            known = _apply_one(target, op, entry)
        except EditorError as error:
            raise EditError(f"opération {index} ({op}) : {error}") from None
        if not known:
            raise EditError(f"opération {index} : op inconnue {op!r}")
    try:
        target.validate()
    except EditorError as error:
        raise EditError(f"modèle invalide après les opérations : {error}") from None
    return target


def _check_paths(paths):
    resolved = set()
    identities = set()
    for raw in paths:
        path = Path(raw)
        if not path.name or os.fspath(raw).endswith(os.sep):
            raise OutputError(f"chemin invalide : {raw!r}")
        try:
            canonical = path.resolve(strict=False)
            try:
                info = path.stat()
            except FileNotFoundError:
                info = None
        except (OSError, RuntimeError, ValueError) as error:
            raise OutputError(f"chemin inaccessible {path} : {error}") from None
        if canonical in resolved:
            raise OutputError(f"collision de chemins : {path}")
        resolved.add(canonical)
        if info is not None:
            if not stat.S_ISREG(info.st_mode):
                raise OutputError(f"fichier régulier attendu : {path}")
            identity = (info.st_dev, info.st_ino)
            if identity in identities:
                raise OutputError(f"collision de chemins : {path}")
            identities.add(identity)


def edit_command(model_path, ops_path, out_path, *, plane_path=None):
    """Prépare toutes les sorties avant de les publier ensemble."""
    paths = [model_path, ops_path, out_path]
    if plane_path is not None:
        paths.append(plane_path)
    _check_paths(paths)
    model = EditorModel.load(model_path)
    operations = load_operations(ops_path)
    updated = apply_operations(model, operations)
    items = [(out_path, updated.to_json().encode("utf-8"))]
    if plane_path is not None:
        items.append((plane_path, updated.to_plane_text().encode("ascii")))
    _atomic_write_many(items, OutputError)
    return updated
