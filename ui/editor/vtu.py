"""Export ParaView `.vtu` (VTK XML ASCII) en lecture seule des modèles T3/Q4.

Le module n'utilise que la bibliothèque standard. Il valide strictement le
modèle et, lorsqu'il est fourni, le résultat `CATORY-EDITOR-RESULT 1` ou `2`
avant de produire un maillage non structuré de triangles (`VTK_TRIANGLE = 5`)
ou de quadrangles (`VTK_QUAD = 9`, résultat `CATORY-EDITOR-RESULT 4`).
Aucun fichier source n'est modifié et l'écriture reste atomique.
"""

from collections.abc import Mapping
from fractions import Fraction
import math
import os
from pathlib import Path
from xml.etree import ElementTree as ET

from .model import EditorError, OutputError, _atomic_write, _temperature_delta

VTK_TRIANGLE = 5
VTK_QUAD = 9
VTK_VERSION = "0.1"
VON_MISES_REL_TOL = 1e-10

_MISSING = object()


class VtuError(EditorError):
    """Modèle, résultat ou destination incompatibles avec l'export VTU."""


def _lookup(result, name):
    if isinstance(result, Mapping):
        if name not in result:
            return _MISSING
        return result[name]
    try:
        return getattr(result, name)
    except AttributeError:
        return _MISSING


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VtuError(f"{label} doit être un nombre")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise VtuError(f"{label} doit être un nombre fini") from None
    if not math.isfinite(number):
        raise VtuError(f"{label} doit être un nombre fini")
    return 0.0 if number == 0.0 else number


def _sequence(value, count, label):
    if not isinstance(value, (list, tuple)):
        raise VtuError(f"{label} doit être une liste")
    if len(value) != count:
        raise VtuError(
            f"{label} de taille {len(value)}, {count} attendu(s)")
    return value


def _vectors(value, count, label, width):
    rows = _sequence(value, count, label)
    cleaned = []
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise VtuError(f"{label} : ligne {index} invalide")
        cleaned.append(tuple(
            _finite(row[column], f"{label}[{index}][{column}]")
            for column in range(width)
        ))
    return cleaned


def _scalars(value, count, label):
    rows = _sequence(value, count, label)
    return [
        _finite(row, f"{label}[{index}]")
        for index, row in enumerate(rows)
    ]


def _expected_von_mises(sxx, syy, sxy, szz, *, strain, index):
    scale = max(abs(sxx), abs(syy), abs(sxy))
    if strain:
        scale = max(scale, abs(szz))
    if scale == 0.0:
        return 0.0
    a = sxx / scale
    b = syy / scale
    c = sxy / scale
    if strain:
        z = szz / scale
        squared = 0.5 * ((a - b) ** 2 + (b - z) ** 2 + (z - a) ** 2) + 3.0 * c * c
    else:
        squared = a * a - a * b + b * b + 3.0 * c * c
    if not math.isfinite(squared) or (not strain and squared <= 0.0):
        raise VtuError(
            f"contraintes du triangle {index} invalides pour von Mises")
    expected = scale * math.sqrt(squared)
    if not math.isfinite(expected):
        raise VtuError(
            f"von Mises[{index}] hors plage après contrôle de cohérence")
    return expected


def _identifier_list(value, label):
    if not isinstance(value, (list, tuple)):
        raise VtuError(f"{label} doit être une liste")
    identifiers = []
    for item in value:
        if isinstance(item, Mapping):
            if "id" not in item:
                raise VtuError(f"{label} : identifiant {item!r} invalide")
            item = item["id"]
        elif not isinstance(item, int) and hasattr(item, "id"):
            item = item.id
        if type(item) is not int:
            raise VtuError(
                f"{label} : identifiant {item!r} invalide (entier attendu)")
        identifiers.append(item)
    return identifiers


def _check_identifiers(model, result):
    """Contrôle les identifiants optionnels explicites du résultat.

    Si le résultat expose `node_ids`/`cell_ids` (ou les alias `nodes` et
    `triangles` portant des identifiants), ces listes doivent correspondre
    exactement, dans le même ordre, aux identifiants du modèle.
    """
    expected = {
        "node_ids": [node.id for node in model.nodes],
        "cell_ids": [cell.id for cell in model.cells],
    }
    aliases = {"node_ids": ("node_ids", "nodes"),
               "cell_ids": ("cell_ids", "triangles")}
    for canonical, names in aliases.items():
        for name in names:
            raw = _lookup(result, name)
            if raw is _MISSING:
                continue
            identifiers = _identifier_list(raw, name)
            if identifiers != expected[canonical]:
                raise VtuError(
                    f"{name} incompatible avec le modèle : "
                    f"{identifiers!r} au lieu de {expected[canonical]!r}")


def _validated_result(model, result):
    """Valide un résultat V1/V2 contre le modèle sans jamais le modifier.

    Contrat des identifiants optionnels : si le résultat fournit `node_ids`
    ou `cell_ids` (ou les alias `nodes` / `triangles` contenant des
    identifiants), chaque liste doit correspondre exactement, dans l'ordre,
    à `[n.id for n in model.nodes]` ou `[t.id for t in model.triangles]`.
    Toute liste fournie qui est réordonnée, incomplète ou erronée est refusée
    par `VtuError` ; en leur absence, les tableaux sont associés par position.
    """
    if result is None:
        raise VtuError("aucun résultat fourni")
    if not isinstance(result, Mapping) and not hasattr(result, "__dict__") \
            and not all(hasattr(result, name) for name in (
                "displacement", "reaction", "stress", "von_mises")):
        raise VtuError("résultat invalide : objet ou dictionnaire attendu")
    _check_identifiers(model, result)

    strain = model.hypothesis == "plane_strain"
    axisymmetric = model.hypothesis == "axisymmetric"
    hypothesis = _lookup(result, "hypothesis")
    if hypothesis is _MISSING:
        hypothesis = "plane_stress"
    if hypothesis not in ("plane_stress", "plane_strain", "axisymmetric"):
        raise VtuError(f"hypothèse du résultat invalide : {hypothesis!r}")
    if hypothesis != model.hypothesis:
        raise VtuError(
            f"hypothèse du résultat incompatible avec le modèle "
            f"({hypothesis!r} au lieu de {model.hypothesis!r})")

    iterations = _lookup(result, "iterations")
    if iterations is not _MISSING:
        if isinstance(iterations, bool) or not isinstance(iterations, int) \
                or iterations < 0:
            raise VtuError("nombre d'itérations du résultat invalide")
    residual = _lookup(result, "residual")
    if residual is not _MISSING:
        value = _finite(residual, "résidu du solveur")
        if value < 0.0:
            raise VtuError("résidu du solveur négatif")
    energy = _lookup(result, "elastic_energy")
    if energy is not _MISSING and energy is not None:
        value = _finite(energy, "énergie élastique")
        if value < 0.0:
            raise VtuError("énergie élastique négative")

    for required in ("displacement", "reaction", "stress", "von_mises"):
        if _lookup(result, required) is _MISSING:
            raise VtuError(f"résultat incomplet : champ {required!r} absent")

    displacements = _vectors(
        _lookup(result, "displacement"), len(model.nodes),
        "déplacements", 2)
    reactions = _vectors(
        _lookup(result, "reaction"), len(model.nodes), "réactions", 2)
    stresses = _vectors(
        _lookup(result, "stress"), len(model.cells),
        "contraintes", 3)
    von_mises_rows = _sequence(
        _lookup(result, "von_mises"), len(model.cells), "von Mises")
    von_mises = [
        _finite(value, f"von Mises[{index}]")
        for index, value in enumerate(von_mises_rows)
    ]

    stress_zz = None
    stress_tt = None
    if strain:
        raw = _lookup(result, "stress_zz")
        if raw is _MISSING or raw is None:
            raise VtuError(
                "résultat en déformations planes : contrainte szz absente")
        stress_zz = _scalars(raw, len(model.cells), "stress_zz")
    elif axisymmetric:
        raw = _lookup(result, "stress_tt")
        if raw is _MISSING or raw is None:
            raw = _lookup(result, "stress_theta")
        if raw is _MISSING or raw is None:
            raw = _lookup(result, "s_theta")
        if raw is _MISSING or raw is None:
            raise VtuError(
                "résultat axisymétrique : contrainte circonférentielle "
                "stress_tt absente")
        stress_tt = _scalars(raw, len(model.triangles), "stress_tt")
        raw_zz = _lookup(result, "stress_zz")
        if raw_zz is not _MISSING and raw_zz is not None:
            if not isinstance(raw_zz, (list, tuple)) or len(raw_zz):
                raise VtuError(
                    "contrainte szz hors plan interdite en axisymétrique")
    else:
        raw = _lookup(result, "stress_zz")
        if raw is not _MISSING and raw is not None:
            if not isinstance(raw, (list, tuple)) or len(raw):
                raise VtuError(
                    "contrainte szz interdite en contraintes planes")

    for index, ((sxx, syy, sxy), vm) in enumerate(zip(stresses, von_mises)):
        if vm < 0.0:
            raise VtuError(f"von Mises[{index}] négatif : {vm!r}")
        if axisymmetric:
            szz = stress_tt[index]
            expected = _expected_von_mises(
                sxx, syy, sxy, szz, strain=True, index=index)
            scale = max(abs(sxx), abs(syy), abs(sxy), abs(szz))
        else:
            szz = stress_zz[index] if strain else 0.0
            expected = _expected_von_mises(
                sxx, syy, sxy, szz, strain=strain, index=index)
            scale = max(abs(sxx), abs(syy), abs(sxy), abs(szz) if strain else 0.0)
        tolerance = VON_MISES_REL_TOL * max(scale, abs(vm), abs(expected))
        if abs(vm - expected) > tolerance:
            raise VtuError(
                f"von Mises[{index}] incohérent avec les contraintes : "
                f"{vm!r} au lieu de {expected!r}")

    return {
        "displacements": displacements,
        "reactions": reactions,
        "stresses": stresses,
        "stress_zz": stress_zz if strain else None,
        "stress_tt": stress_tt if axisymmetric else None,
        "von_mises": von_mises,
        "strain": strain,
        "axisymmetric": axisymmetric,
    }


def _cell_group_ids(model):
    """Identifiants 1..k des groupes de cellules triés, 0 hors groupe."""
    names = sorted(model.groups.cells)
    identifiers = {cell.id: 0 for cell in model.cells}
    for identifier, name in enumerate(names, 1):
        for cell in model.groups.cells[name]:
            if cell in identifiers and identifiers[cell] == 0:
                identifiers[cell] = identifier
    return [identifiers[cell.id] for cell in model.cells]


def _number(value):
    return repr(0.0 if value == 0.0 else float(value))


def _data_array(parent, kind, name, rows, *, components=None):
    attributes = {
        "type": kind,
        "Name": name,
        "format": "ascii",
    }
    if components is not None:
        attributes["NumberOfComponents"] = str(len(components))
        for index, component in enumerate(components):
            attributes[f"ComponentName{index}"] = component
    element = ET.SubElement(parent, "DataArray", attributes)
    def token(value):
        if kind == "Float64":
            return _number(value)
        return str(int(value))

    lines = []
    for row in rows:
        if isinstance(row, (list, tuple)):
            lines.append(" ".join(token(value) for value in row))
        else:
            lines.append(token(row))
    element.text = "\n" + "\n".join(lines) + "\n"
    return element


def _build_vtu(model, result):
    model.validate()
    validated = None if result is None else _validated_result(model, result)
    resolved = model.resolved_cell_materials()

    root = ET.Element("VTKFile", {
        "type": "UnstructuredGrid",
        "version": VTK_VERSION,
        "byte_order": "LittleEndian",
    })
    grid = ET.SubElement(root, "UnstructuredGrid")
    piece = ET.SubElement(grid, "Piece", {
        "NumberOfPoints": str(len(model.nodes)),
        "NumberOfCells": str(len(model.cells)),
    })

    point_data = ET.SubElement(piece, "PointData")
    cell_data = ET.SubElement(piece, "CellData")

    if validated is not None:
        _data_array(
            point_data, "Float64", "displacement_m",
            [(ux, uy, 0.0) for ux, uy in validated["displacements"]],
            components=("X", "Y", "Z"))
        _data_array(
            point_data, "Float64", "reaction_N",
            [(rx, ry, 0.0) for rx, ry in validated["reactions"]],
            components=("X", "Y", "Z"))
        if validated["axisymmetric"]:
            _data_array(
                cell_data, "Float64", "srr_Pa",
                [stress[0] for stress in validated["stresses"]])
            _data_array(
                cell_data, "Float64", "szz_Pa",
                [stress[1] for stress in validated["stresses"]])
            _data_array(
                cell_data, "Float64", "stt_Pa", validated["stress_tt"])
            _data_array(
                cell_data, "Float64", "srz_Pa",
                [stress[2] for stress in validated["stresses"]])
        else:
            _data_array(
                cell_data, "Float64", "sxx_Pa",
                [stress[0] for stress in validated["stresses"]])
            _data_array(
                cell_data, "Float64", "syy_Pa",
                [stress[1] for stress in validated["stresses"]])
            _data_array(
                cell_data, "Float64", "sxy_Pa",
                [stress[2] for stress in validated["stresses"]])
            if validated["strain"]:
                _data_array(
                    cell_data, "Float64", "szz_Pa", validated["stress_zz"])
        _data_array(
            cell_data, "Float64", "von_mises_Pa", validated["von_mises"])

    if model.thermal_load is not None:
        load = model.thermal_load
        temperatures = {
            node_id: value
            for node_id, value in load.nodal_temperatures_K
        }
        ordered_temperatures = []
        deltas = []
        for node in model.nodes:
            temperature = temperatures[node.id]
            delta = _temperature_delta(
                temperature, load.reference_temperature_K, node.id,
                error_cls=VtuError)
            ordered_temperatures.append(temperature)
            deltas.append(delta)
        _data_array(
            point_data, "Float64", "temperature_K", ordered_temperatures)
        _data_array(
            point_data, "Float64", "delta_temperature_K", deltas)

    _data_array(
        cell_data, "Int64", "cell_id",
        [[cell.id] for cell in model.cells])
    _data_array(
        cell_data, "Float64", "young_Pa",
        [[resolved.get(cell.id, model.material).E_Pa]
         for cell in model.cells])
    _data_array(
        cell_data, "Float64", "poisson",
        [[resolved.get(cell.id, model.material).nu]
         for cell in model.cells])
    if model.hypothesis != "axisymmetric":
        _data_array(
            cell_data, "Float64", "thickness_m",
            [[model.thickness_m] for _ in model.cells])
    if model.groups.cells:
        _data_array(
            cell_data, "Int64", "material_group_id",
            [[identifier] for identifier in _cell_group_ids(model)])

    points = ET.SubElement(piece, "Points")
    _data_array(
        points, "Float64", "points",
        [(node.x_m, node.y_m, 0.0) for node in model.nodes],
        components=("X", "Y", "Z"))

    node_index = {node.id: idx for idx, node in enumerate(model.nodes)}
    cells = ET.SubElement(piece, "Cells")
    _data_array(
        cells, "Int64", "connectivity",
        [[node_index[node] for node in cell.nodes] for cell in model.cells])
    width = 4 if model.quads else 3
    _data_array(
        cells, "Int64", "offsets",
        [[width * index] for index in range(1, len(model.cells) + 1)])
    vtk_type = VTK_QUAD if model.quads else VTK_TRIANGLE
    _data_array(
        cells, "UInt8", "types",
        [[vtk_type] for _ in model.cells])

    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + body + "\n"


def render_vtu(model, *, result=None) -> str:
    """Produit un VTU XML ASCII sans modifier le modèle ni le résultat."""
    return _build_vtu(model, result)


def _canonical_path(value):
    try:
        return Path(value).resolve(strict=False)
    except (OSError, RuntimeError):
        return Path(os.path.abspath(value))


def _same_path(first, second):
    if Path(first) == Path(second):
        return True
    try:
        if os.path.samefile(first, second):
            return True
    except OSError:
        pass
    return _canonical_path(first) == _canonical_path(second)


def _write_vtu_checks(target, protected_paths):
    if target.is_symlink():
        raise VtuError(
            f"la destination VTU ne peut pas être un lien symbolique : {target}")
    for protected in protected_paths:
        if _same_path(target, protected):
            raise VtuError(
                f"collision de chemins : la sortie VTU {str(target)!r} "
                f"désigne le chemin protégé {str(protected)!r}")


def write_vtu(model, path, *, result=None, protected_paths=()) -> Path:
    """Écrit atomiquement le VTU et renvoie le chemin de destination.

    Refuse explicitement toute destination qui est un lien symbolique (même
    pendant) ainsi que toute collision avec les chemins fournis dans
    `protected_paths` (comparaison exacte, résolue ou par inode). Le verrou
    partagé et les répertoires restent refusés par l'écriture atomique.
    """
    target = Path(path)
    _write_vtu_checks(target, protected_paths)
    text = _build_vtu(model, result)
    try:
        payload = text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise OutputError(
            f"caractère non encodable dans le VTU : {error}") from error
    _atomic_write(target, payload, OutputError)
    return target
