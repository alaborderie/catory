"""Import strict Gmsh MSH 2.2 ASCII 2D vers le modèle ingénieur Catory.

Seuls les éléments linéaires sont acceptés : points (15), segments (1) comme
arêtes de bord, puis soit des triangles T3 (2), soit des quadrangles Q4 (3),
jamais les deux. Les coordonnées sont converties en mètres SI depuis une unité
explicite m ou mm.
"""

from dataclasses import dataclass
from pathlib import Path
import re

from .model import (
    DEFAULT_HYPOTHESIS, EditorError, EditorModel, ElasticMaterial, Groups,
    ModelError, Node, Quad, Triangle, length_scale, _number as check_number,
    _number_text,
)

_ALLOWED_SECTIONS = {"MeshFormat", "PhysicalNames", "Nodes", "Elements"}
_SECTION_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_PHYSICAL_NAME = re.compile(
    r'^([0-9]+)\s+([0-9]+)\s+"(.*)"$')
_NODE_COUNT = {1: 2, 2: 3, 3: 4, 15: 1}


class GmshError(EditorError):
    """Fichier Gmsh absent, non conforme ou hors périmètre."""


@dataclass(frozen=True)
class GmshMesh:
    """Maillage Gmsh 2.2 2D validé, déjà converti en SI."""

    nodes: tuple
    triangles: tuple
    groups: Groups
    source_unit: str
    quads: tuple = ()

    def to_model(self, E_Pa, nu, thickness_m):
        return EditorModel(
            list(self.nodes), list(self.triangles),
            ElasticMaterial(E_Pa, nu), thickness_m,
            groups=self.groups, quads=list(self.quads))


def _fail(message):
    raise GmshError(message)


def _int_token(token, what, line):
    if not re.fullmatch(r"[0-9]+", token):
        _fail(f"ligne {line} : entier attendu pour {what}, reçu {token!r}")
    if len(token) > 19:
        _fail(f"ligne {line} : entier trop grand pour {what}")
    try:
        return int(token)
    except (ValueError, OverflowError):
        _fail(f"ligne {line} : entier trop grand pour {what}")


def _number_token(token, what, line):
    return _number_text(
        token, what,
        error=lambda message: GmshError(f"ligne {line} : {message}"))


def _scaled_coordinate(value, scale, what, line):
    if value == 0.0:
        return 0.0
    scaled = value * scale
    if scaled == 0.0:
        _fail(f"ligne {line} : {what} converti sous-flux vers zéro")
    try:
        return check_number(scaled, f"ligne {line} : {what} converti")
    except ModelError as error:
        _fail(str(error))


def _check_text(text):
    if not isinstance(text, str):
        _fail("contenu Gmsh texte attendu")
    if "\x00" in text:
        _fail("fichier Gmsh binaire ou avec octet nul interdit (ASCII seul)")
    if text.startswith("\ufeff"):
        _fail("BOM UTF-8 interdit dans un fichier Gmsh ASCII 2.2")
    if "\r" in text:
        normalized = text.replace("\r\n", "\n")
        if "\r" in normalized:
            _fail("retour chariot isolé interdit dans le fichier Gmsh")
        text = normalized
    for character in text:
        code = ord(character)
        if code < 32 and character not in "\n\t":
            _fail("caractère de contrôle interdit dans le fichier Gmsh")
        if 0xD800 <= code <= 0xDFFF:
            _fail("caractère surrogate isolé interdit dans le fichier Gmsh")
    return text


def _read_sections(text):
    lines = text.split("\n")
    sections = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        line_number = index + 1
        if line.strip() == "":
            index += 1
            continue
        if line != line.strip():
            _fail(f"ligne {line_number} : espaces parasites autour de "
                  f"la section {line!r}")
        if not line.startswith("$") or line.startswith("$End"):
            _fail(f"ligne {line_number} : ligne inattendue hors section "
                  f"{line!r}")
        name = line[1:]
        if not _SECTION_NAME.fullmatch(name):
            _fail(f"ligne {line_number} : nom de section invalide {line!r}")
        if name not in _ALLOWED_SECTIONS:
            _fail(f"ligne {line_number} : section Gmsh non prise en charge "
                  f"${name} (sections acceptées : "
                  f"{', '.join(sorted(_ALLOWED_SECTIONS))})")
        if name in sections:
            _fail(f"ligne {line_number} : section ${name} en double")
        end = f"$End{name}"
        body = []
        index += 1
        while index < len(lines) and lines[index] != end:
            if lines[index].strip() == "":
                _fail(f"ligne {index + 1} : ligne vide interdite dans "
                      f"${name}")
            body.append((index + 1, lines[index]))
            index += 1
        if index >= len(lines):
            _fail(f"section ${name} sans marqueur {end}")
        sections[name] = body
        index += 1
    return sections


def _parse_format(body):
    if len(body) != 1:
        _fail("section $MeshFormat : une seule ligne attendue")
    line_number, line = body[0]
    fields = line.split()
    if len(fields) != 3:
        _fail(f"ligne {line_number} : $MeshFormat attend '2.2 0 8'")
    version, file_type, data_size = fields
    if version != "2.2":
        _fail(f"ligne {line_number} : version Gmsh {version!r} non prise en "
              "charge (seule 2.2 ASCII est acceptée)")
    if file_type != "0":
        _fail(f"ligne {line_number} : fichier Gmsh binaire interdit "
              f"(file-type {file_type!r}, ASCII 0 attendu)")
    if _int_token(data_size, "data-size", line_number) != 8:
        _fail(f"ligne {line_number} : $MeshFormat data-size doit valoir 8")


def _parse_physical_names(body):
    if not body:
        _fail("section $PhysicalNames vide")
    header_line, header = body[0]
    fields = header.split()
    if len(fields) != 1:
        _fail(f"ligne {header_line} : en-tête $PhysicalNames invalide")
    count = _int_token(fields[0], "nombre de noms physiques", header_line)
    if len(body) - 1 != count:
        _fail(f"ligne {header_line} : $PhysicalNames déclare {count} noms, "
              f"{len(body) - 1} lignes trouvées")
    names = {}
    by_name = {}
    for line_number, line in body[1:]:
        match = _PHYSICAL_NAME.fullmatch(line)
        if not match:
            _fail(f"ligne {line_number} : nom physique mal formé {line!r}")
        dimension = _int_token(match.group(1), "dimension physique",
                               line_number)
        tag = _int_token(match.group(2), "tag physique", line_number)
        name = match.group(3)
        if dimension not in (0, 1, 2, 3):
            _fail(f"ligne {line_number} : dimension physique invalide "
                  f"{dimension}")
        if tag == 0:
            _fail(f"ligne {line_number} : tag physique nul interdit")
        if not name:
            _fail(f"ligne {line_number} : nom physique vide")
        for character in name:
            code = ord(character)
            if code < 32:
                _fail(f"ligne {line_number} : caractère de contrôle dans le "
                      "nom physique")
            if 0xD800 <= code <= 0xDFFF:
                _fail(f"ligne {line_number} : caractère surrogate isolé dans "
                      "le nom physique")
        key = (dimension, tag)
        if key in names:
            _fail(f"ligne {line_number} : nom physique en double pour "
                  f"dimension {dimension} tag {tag}")
        if name in by_name and by_name[name] != key:
            _fail(f"ligne {line_number} : nom physique {name!r} déjà utilisé "
                  f"pour dimension {by_name[name][0]} tag {by_name[name][1]}")
        names[key] = name
        by_name[name] = key
    return names


def _parse_nodes(body, scale):
    if not body:
        _fail("section $Nodes vide")
    header_line, header = body[0]
    fields = header.split()
    if len(fields) != 1:
        _fail(f"ligne {header_line} : en-tête $Nodes invalide")
    count = _int_token(fields[0], "nombre de nœuds", header_line)
    if count <= 0:
        _fail(f"ligne {header_line} : $Nodes doit contenir au moins un nœud")
    if count > 1_000_000:
        _fail(f"ligne {header_line} : trop de nœuds ({count}, maximum 1000000)")
    if len(body) - 1 != count:
        _fail(f"ligne {header_line} : $Nodes déclare {count} nœuds, "
              f"{len(body) - 1} lignes trouvées")
    node_index = {}
    nodes = []
    base_z = None
    for position, (line_number, line) in enumerate(body[1:], 1):
        fields = line.split()
        if len(fields) != 4:
            _fail(f"ligne {line_number} : nœud mal formé {line!r}")
        gmsh_id = _int_token(fields[0], "identifiant de nœud", line_number)
        if gmsh_id == 0:
            _fail(f"ligne {line_number} : identifiant de nœud nul interdit")
        if gmsh_id in node_index:
            _fail(f"ligne {line_number} : identifiant de nœud en double "
                  f"{gmsh_id}")
        x = _number_token(fields[1], "coordonnée x", line_number)
        y = _number_token(fields[2], "coordonnée y", line_number)
        z = _number_token(fields[3], "coordonnée z", line_number)
        if base_z is None:
            base_z = z
        elif z != base_z:
            _fail(f"ligne {line_number} : maillage non planaire, z={z!r} "
                  f"diffère de {base_z!r}")
        x_m = _scaled_coordinate(x, scale, "coordonnée x", line_number)
        y_m = _scaled_coordinate(y, scale, "coordonnée y", line_number)
        model_id = position
        node_index[gmsh_id] = model_id
        nodes.append(Node(model_id, x_m, y_m))
    return node_index, tuple(nodes)


def _parse_elements(body, node_index):
    if not body:
        _fail("section $Elements vide")
    header_line, header = body[0]
    fields = header.split()
    if len(fields) != 1:
        _fail(f"ligne {header_line} : en-tête $Elements invalide")
    count = _int_token(fields[0], "nombre d'éléments", header_line)
    if len(body) - 1 != count:
        _fail(f"ligne {header_line} : $Elements déclare {count} éléments, "
              f"{len(body) - 1} lignes trouvées")
    element_ids = set()
    triangles = []
    quads = []
    cell_physical = {}
    boundary_specs = []
    point_specs = []
    for line_number, line in body[1:]:
        fields = line.split()
        if len(fields) < 3:
            _fail(f"ligne {line_number} : élément mal formé {line!r}")
        element_id = _int_token(fields[0], "identifiant d'élément", line_number)
        if element_id == 0:
            _fail(f"ligne {line_number} : identifiant d'élément nul interdit")
        if element_id in element_ids:
            _fail(f"ligne {line_number} : identifiant d'élément en double "
                  f"{element_id}")
        element_ids.add(element_id)
        element_type = _int_token(fields[1], "type d'élément", line_number)
        tag_count = _int_token(fields[2], "nombre de tags", line_number)
        if element_type not in _NODE_COUNT:
            _fail(f"ligne {line_number} : type d'élément Gmsh {element_type} "
                  "non pris en charge (types linéaires acceptés : "
                  "1 segment, 2 triangle T3, 3 quadrangle Q4, 15 point)")
        node_count = _NODE_COUNT[element_type]
        expected = 3 + tag_count + node_count
        if len(fields) != expected:
            _fail(f"ligne {line_number} : élément {element_id} : "
                  f"{expected} champs attendus, {len(fields)} reçus")
        tags = [
            _int_token(token, "tag d'élément", line_number)
            for token in fields[3:3 + tag_count]
        ]
        node_ids = []
        for token in fields[3 + tag_count:]:
            gmsh_node = _int_token(token, "identifiant de nœud référencé",
                                   line_number)
            if gmsh_node not in node_index:
                _fail(f"ligne {line_number} : l'élément {element_id} "
                      f"référence le nœud inconnu {gmsh_node}")
            node_ids.append(node_index[gmsh_node])
        if len(set(node_ids)) != node_count:
            _fail(f"ligne {line_number} : l'élément {element_id} répète un "
                  "nœud")
        physical_tag = tags[0] if tags and tags[0] != 0 else None
        if element_type in (2, 3):
            if (triangles if element_type == 3 else quads):
                _fail(f"ligne {line_number} : maillage mixte T3/Q4 refusé "
                      "(le solveur Q4 n'accepte que des quadrangles et plane "
                      "que des triangles)")
            if element_type == 2:
                cell_id = len(triangles) + 1
                triangles.append(Triangle(cell_id, *node_ids))
            else:
                cell_id = len(quads) + 1
                quads.append(Quad(cell_id, *node_ids))
            if physical_tag is not None:
                cell_physical.setdefault((2, physical_tag), (line_number,
                                                              []))[1].append(
                    cell_id)
        elif element_type == 1:
            a, b = node_ids
            boundary_specs.append((line_number, element_id,
                                   (min(a, b), max(a, b)), physical_tag))
        else:
            point_specs.append((line_number, element_id, node_ids[0],
                                physical_tag))
    if not triangles and not quads:
        _fail("le maillage Gmsh ne contient aucun triangle T3 (type 2) "
              "ni quadrangle Q4 (type 3)")
    return (tuple(triangles), tuple(quads), cell_physical, boundary_specs,
            point_specs)


def parse_gmsh_text(text, *, unit):
    """Analyse stricte d'un texte MSH 2.2 ASCII 2D, unité explicite m ou mm."""
    scale = length_scale(unit)
    text = _check_text(text)
    sections = _read_sections(text)
    for required in ("MeshFormat", "Nodes", "Elements"):
        if required not in sections:
            _fail(f"section ${required} manquante")
    _parse_format(sections["MeshFormat"])
    physical_names = {}
    if "PhysicalNames" in sections:
        physical_names = _parse_physical_names(sections["PhysicalNames"])
    node_index, nodes = _parse_nodes(sections["Nodes"], scale)
    triangles, quads, cell_physical, boundary_specs, point_specs = \
        _parse_elements(sections["Elements"], node_index)

    group_dimensions = {}
    group_tags = {}
    seen_physical = set()

    def record_group(dimension, tag, line_number):
        name = physical_names.get((dimension, tag), str(tag))
        if not name:
            _fail(f"ligne {line_number} : nom de groupe vide")
        if name in group_dimensions and group_dimensions[name] != dimension:
            _fail(f"ligne {line_number} : nom de groupe {name!r} utilisé "
                  "pour plusieurs dimensions")
        if name in group_tags and group_tags[name] != (dimension, tag):
            _fail(f"ligne {line_number} : nom de groupe {name!r} ambigu pour "
                  f"plusieurs tags physiques")
        group_dimensions[name] = dimension
        group_tags[name] = (dimension, tag)
        seen_physical.add((dimension, tag))
        return name

    node_groups = {}
    cell_groups = {}
    edge_groups = {}

    for (dimension, tag), (line_number, members) in \
            sorted(cell_physical.items()):
        name = record_group(dimension, tag, line_number)
        cell_groups.setdefault(name, set()).update(members)

    edge_keys = set()
    for cell in triangles + quads:
        corners = cell.nodes
        for first, second in zip(corners, corners[1:] + corners[:1]):
            edge_keys.add((min(first, second), max(first, second)))

    for line_number, element_id, edge, tag in boundary_specs:
        if edge not in edge_keys:
            _fail(f"ligne {line_number} : le segment {element_id} ({edge}) "
                  "n'est l'arête d'aucun "
                  f"{'quadrangle Q4' if quads else 'triangle T3'}")
        if tag is not None:
            name = record_group(1, tag, line_number)
            edge_groups.setdefault(name, set()).add(edge)

    for line_number, element_id, node, tag in point_specs:
        if tag is not None:
            name = record_group(0, tag, line_number)
            node_groups.setdefault(name, set()).add(node)

    unused_names = sorted(set(physical_names) - seen_physical)
    if unused_names:
        dimension, tag = unused_names[0]
        _fail(
            f"nom physique ({dimension}, {tag}) "
            f"{physical_names[(dimension, tag)]!r} ne référence aucun élément")
    groups = Groups(
        nodes={name: tuple(sorted(members))
               for name, members in sorted(node_groups.items())},
        edges={name: tuple(sorted(members))
               for name, members in sorted(edge_groups.items())},
        cells={name: tuple(sorted(members))
               for name, members in sorted(cell_groups.items())},
    )
    try:
        EditorModel(
            list(nodes), list(triangles),
            ElasticMaterial(1.0, 0.0), 1.0, groups=groups,
            quads=list(quads))
    except ModelError as error:
        _fail(f"maillage Gmsh invalide : {error}")
    return GmshMesh(
        nodes=nodes, triangles=triangles, groups=groups, source_unit=unit,
        quads=quads)


def read_gmsh(path, *, unit):
    """Lit un fichier MSH 2.2 ASCII 2D et renvoie un GmshMesh SI validé."""
    length_scale(unit)
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        _fail(f"impossible de lire le maillage Gmsh {path} : {error}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail(f"fichier Gmsh non UTF-8 ou binaire : {path}")
    return parse_gmsh_text(text, unit=unit)


def import_gmsh(path, *, unit, E_Pa, nu, thickness_m,
                hypothesis=DEFAULT_HYPOTHESIS):
    """Importe un MSH 2.2 dans un EditorModel SI avec matériau et épaisseur."""
    mesh = read_gmsh(path, unit=unit)
    model = mesh.to_model(E_Pa, nu, thickness_m)
    model.set_hypothesis(hypothesis)
    return model
