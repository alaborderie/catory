"""Reader for ASCII Gmsh .msh files, versions 2.2 and 4.1.

Only linear triangle (2D) and tetrahedron (3D) meshes are supported. Physical
curve groups become boundary groups in 2D, surface groups become boundary
groups in 3D and cell groups in 2D, and volume groups become cell groups in
3D. The returned mesh is a `catory.Mesh` and the cell groups are
`catory.CellGroup` objects bound to that exact mesh.
"""

from itertools import combinations
import math
from pathlib import Path
import re

from .errors import ModelError
from .mesh import CellGroup, Mesh

_SUPPORTED_VERSIONS = ("2.2", "4.1")
_NODE_COUNT = {1: 2, 2: 3, 4: 4}
_ELEMENT_DIM = {1: 1, 2: 2, 4: 3}
_PHYSICAL_NAME = re.compile(r'^\s*(-?\d+)\s+(-?\d+)\s+"(.*)"\s*$')


def read_gmsh(path):
    """Read an ASCII Gmsh .msh file (format 2.2 or 4.1).

    Returns `(mesh, cell_groups)` where `mesh` is a `catory.Mesh` with its
    boundary groups filled and `cell_groups` is a `{name: CellGroup}` dict.
    Every cell group is bound to that exact `mesh`. Physical names come from
    `$PhysicalNames` when present, otherwise the numeric physical tags are
    used as names. Empty cell groups are omitted.
    """
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise ModelError(f"cannot read Gmsh mesh {path!s}: {error}") from None
    if b"\x00" in data:
        raise ModelError("binary .msh files are not supported (ASCII only)")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ModelError("binary or non-UTF-8 .msh files are not supported (ASCII only)") from None
    if text.startswith("\ufeff"):
        text = text[1:]

    sections = _read_sections(text)
    if "MeshFormat" not in sections:
        raise ModelError("invalid Gmsh file: missing $MeshFormat section")
    version = _parse_mesh_format(sections["MeshFormat"])
    for required in ("Nodes", "Elements"):
        if required not in sections:
            raise ModelError(f"invalid Gmsh file: missing ${required} section")
    if "Periodic" in sections:
        raise ModelError("invalid Gmsh file: periodic entities are not supported")

    physical_names = {}
    if "PhysicalNames" in sections:
        physical_names = _parse_physical_names(sections["PhysicalNames"])
    if version == "4.1" and "Entities" not in sections:
        # Physical tags live in $Entities in format 4.1: without it,
        # every physical group would silently vanish.
        raise ModelError(
            "invalid Gmsh file: format 4.1 requires an $Entities section "
            "to resolve physical groups")
    entities = {}
    if "Entities" in sections:
        entities = _parse_entities(sections["Entities"])

    if version == "2.2":
        node_index, coordinates = _parse_nodes_v22(sections["Nodes"])
        raw_elements = _parse_elements_v22(sections["Elements"], node_index)
    else:
        node_index, coordinates = _parse_nodes_v41(sections["Nodes"], entities)
        raw_elements = _parse_elements_v41(sections["Elements"], node_index, entities)
    if not coordinates:
        raise ModelError("invalid Gmsh file: $Nodes contains no node")

    element_types = {element[0] for element in raw_elements}
    if 4 in element_types:
        dimension = 3
    elif 2 in element_types:
        dimension = 2
    else:
        raise ModelError("invalid Gmsh file: the mesh has no cell "
                         "(no type 2 triangle or type 4 tetrahedron element)")

    if dimension == 2:
        base_z = coordinates[0][2]
        for index, point in enumerate(coordinates):
            if point[2] != base_z:
                raise ModelError(
                    f"invalid Gmsh file: nonplanar 2D mesh: z coordinate "
                    f"{point[2]!r} of point {index} differs from {base_z!r}")
        points = [(x, y) for x, y, _ in coordinates]
    else:
        points = coordinates

    cells = []
    seen_cells = set()
    cell_members = {}
    boundary_members = []
    contributors = {}

    def names_for(tags, dim):
        names = []
        for tag in tags:
            if tag == 0:
                continue
            name = physical_names.get((dim, tag), str(tag))
            contributors.setdefault((dim, name), set()).add(tag)
            if name not in names:
                names.append(name)
        return names

    for element_type, element_dim, nodes, physical_tags in raw_elements:
        if element_type == (2 if dimension == 2 else 4):
            key = tuple(sorted(nodes))
            if key in seen_cells:
                raise ModelError(
                    f"invalid Gmsh file: duplicate cell {nodes} "
                    "(overlapping physical groups on the same element are not supported)")
            seen_cells.add(key)
            index = len(cells)
            cells.append(nodes)
            for name in names_for(physical_tags, dimension):
                cell_members.setdefault(name, []).append(index)
        elif ((dimension == 2 and element_type == 1)
              or (dimension == 3 and element_type == 2)):
            candidate = tuple(sorted(nodes))
            boundary_members.append((candidate, names_for(physical_tags, element_dim)))
        elif dimension == 3 and element_type == 1:
            raise ModelError("invalid Gmsh file: unsupported Gmsh element type 1 "
                             "in a 3D mesh (line elements are only boundary facets in 2D)")
        else:  # pragma: no cover - element parsing already rejected other types
            raise ModelError(f"invalid Gmsh file: unsupported Gmsh element type {element_type}")

    if not cells:
        raise ModelError("invalid Gmsh file: the mesh has no cell")

    for (dim, name), tags in sorted(contributors.items()):
        if len(tags) > 1:
            raise ModelError(
                f"invalid Gmsh file: physical name {name!r} at dimension {dim} "
                f"matches distinct physical tags {sorted(tags)}")

    cell_facets = set()
    for cell in cells:
        for facet in combinations(cell, dimension):
            cell_facets.add(tuple(sorted(facet)))

    boundary_sets = {}
    facet_kind = "edge" if dimension == 2 else "face"
    for facet, names in boundary_members:
        if facet not in cell_facets:
            hint = ""
            if dimension == 3:
                hint = " (mixed triangle and tetrahedron cells are not supported)"
            raise ModelError(
                f"invalid Gmsh file: boundary facet {facet} does not match any "
                f"cell {facet_kind}{hint}")
        for name in names:
            boundary_sets.setdefault(name, set()).add(facet)

    boundary_groups = {name: sorted(facets)
                       for name, facets in sorted(boundary_sets.items())}
    cell_names = set(cell_members)
    collisions = sorted(cell_names & set(boundary_groups))
    if collisions:
        raise ModelError(
            f"invalid Gmsh file: name {collisions[0]!r} is used for both "
            "a boundary group and a cell group")

    mesh = Mesh(points, cells, boundaries=boundary_groups)
    cell_groups = {}
    for name in sorted(cell_names):
        indices = []
        seen = set()
        for index in cell_members[name]:
            if index not in seen:
                seen.add(index)
                indices.append(index)
        if indices:
            cell_groups[name] = CellGroup(mesh, indices)
    return mesh, cell_groups


def _nonempty(lines):
    return [line.strip() for line in lines if line.strip()]


def _read_sections(text):
    lines = text.splitlines()
    sections = {}
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if not line.startswith("$") or line.startswith("$End"):
            raise ModelError(
                f"invalid Gmsh file: unexpected line outside a section: {lines[index]!r}")
        name = line[1:]
        if not name:
            raise ModelError("invalid Gmsh file: empty section marker")
        end = f"$End{name}"
        body = []
        index += 1
        while index < len(lines) and lines[index].strip() != end:
            body.append(lines[index])
            index += 1
        if index >= len(lines):
            raise ModelError(f"invalid Gmsh file: missing {end} for section ${name}")
        if name in sections:
            raise ModelError(f"invalid Gmsh file: duplicate section ${name}")
        sections[name] = body
        index += 1
    return sections


def _integer(token, what):
    try:
        if not token.isascii() or "_" in token:
            raise ValueError
        value = int(token)
    except (TypeError, ValueError):
        raise ModelError(
            f"invalid Gmsh file: expected an integer for {what}, got {token!r}") from None
    return value


def _number(token, what):
    try:
        if not token.isascii() or "_" in token:
            raise ValueError
        value = float(token)
    except (TypeError, ValueError):
        raise ModelError(
            f"invalid Gmsh file: expected a number for {what}, got {token!r}") from None
    if not math.isfinite(value):
        raise ModelError(f"invalid Gmsh file: non-finite {what} {token!r}")
    return value


def _parse_mesh_format(lines):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $MeshFormat section")
    fields = entries[0].split()
    if len(entries) != 1 or len(fields) != 3:
        raise ModelError(f"invalid Gmsh file: malformed $MeshFormat line {entries[0]!r}")
    version = fields[0]
    if version not in _SUPPORTED_VERSIONS:
        raise ModelError(
            f"unsupported Gmsh format version {version!r} "
            f"(supported versions: {', '.join(_SUPPORTED_VERSIONS)})")
    file_type = fields[1]
    if file_type != "0":
        raise ModelError(
            f"binary .msh files are not supported (file-type {file_type!r}, ASCII only)")
    if _integer(fields[2], "data size") <= 0:
        raise ModelError("invalid Gmsh file: data size must be positive")
    return version


def _parse_physical_names(lines):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $PhysicalNames section")
    header = entries[0].split()
    if len(header) != 1:
        raise ModelError(
            f"invalid Gmsh file: malformed $PhysicalNames header {entries[0]!r}")
    count = _integer(header[0], "physical name count")
    if count < 0:
        raise ModelError("invalid Gmsh file: negative physical name count")
    lines = entries[1:]
    if len(lines) != count:
        raise ModelError(
            f"invalid Gmsh file: $PhysicalNames declares {count} names, got {len(lines)}")
    names = {}
    for line in lines:
        found = _PHYSICAL_NAME.match(line)
        if not found:
            raise ModelError(f"invalid Gmsh file: malformed physical name line {line!r}")
        dim = _integer(found.group(1), "physical name dimension")
        tag = _integer(found.group(2), "physical name tag")
        name = found.group(3)
        if dim not in (0, 1, 2, 3):
            raise ModelError(
                f"invalid Gmsh file: invalid physical name dimension {dim}")
        if not name:
            raise ModelError("invalid Gmsh file: empty physical group name")
        key = (dim, tag)
        if key in names:
            raise ModelError(
                f"invalid Gmsh file: duplicate physical name for dim {dim} tag {tag}")
        names[key] = name
    return names


def _parse_entities(lines):
    entries = _nonempty(lines)
    if not entries:
        return {}
    header = entries[0].split()
    if len(header) != 4:
        raise ModelError(f"invalid Gmsh file: malformed $Entities header {entries[0]!r}")
    counts = [_integer(token, "entity count") for token in header]
    if any(count < 0 for count in counts):
        raise ModelError("invalid Gmsh file: negative entity count")
    lines = entries[1:]
    if len(lines) != sum(counts):
        raise ModelError(
            f"invalid Gmsh file: $Entities declares {sum(counts)} entities, "
            f"got {len(lines)}")
    entities = {}
    position = 0
    for _ in range(counts[0]):
        fields = lines[position].split()
        position += 1
        if len(fields) < 5:
            raise ModelError(f"invalid Gmsh file: malformed point entity line {lines[position - 1]!r}")
        tag = _integer(fields[0], "point entity tag")
        if (0, tag) in entities:
            raise ModelError(f"invalid Gmsh file: duplicate entity (dimension 0, tag {tag})")
        for token in fields[1:4]:
            _number(token, "entity coordinate")
        number = _integer(fields[4], "physical tag count")
        if number < 0 or len(fields) != 5 + number:
            raise ModelError(
                f"invalid Gmsh file: malformed point entity line {lines[position - 1]!r}")
        entities[(0, tag)] = [_integer(token, "physical tag")
                              for token in fields[5:5 + number]]
    for dim, count in ((1, counts[1]), (2, counts[2]), (3, counts[3])):
        bound_name = {1: "point", 2: "curve", 3: "surface"}[dim]
        for _ in range(count):
            fields = lines[position].split()
            position += 1
            if len(fields) < 8:
                raise ModelError(
                    f"invalid Gmsh file: malformed dimension {dim} entity line "
                    f"{lines[position - 1]!r}")
            tag = _integer(fields[0], "entity tag")
            if (dim, tag) in entities:
                raise ModelError(f"invalid Gmsh file: duplicate entity (dimension {dim}, tag {tag})")
            for token in fields[1:7]:
                _number(token, "entity bound")
            number = _integer(fields[7], "physical tag count")
            if number < 0:
                raise ModelError(
                    f"invalid Gmsh file: malformed dimension {dim} entity line "
                    f"{lines[position - 1]!r}")
            if len(fields) <= 8 + number:
                raise ModelError(
                    f"invalid Gmsh file: dimension {dim} entity {tag} lacks "
                    f"its bounding {bound_name} count")
            bounding = _integer(fields[8 + number], f"bounding {bound_name} count")
            if bounding < 0 or len(fields) != 9 + number + bounding:
                raise ModelError(
                    f"invalid Gmsh file: malformed dimension {dim} entity line "
                    f"{lines[position - 1]!r}")
            for token in fields[9 + number:]:
                _integer(token, f"bounding {bound_name} tag")
            entities[(dim, tag)] = [_integer(token, "physical tag")
                                    for token in fields[8:8 + number]]
    return entities


def _parse_nodes_v22(lines):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $Nodes section")
    header = entries[0].split()
    if len(header) != 1:
        raise ModelError(f"invalid Gmsh file: malformed $Nodes header {entries[0]!r}")
    count = _integer(header[0], "node count")
    if count < 0:
        raise ModelError("invalid Gmsh file: negative node count")
    node_lines = entries[1:]
    if len(node_lines) != count:
        raise ModelError(
            f"invalid Gmsh file: $Nodes declares {count} nodes, got {len(node_lines)}")
    node_index = {}
    coordinates = []
    for line in node_lines:
        fields = line.split()
        if len(fields) != 4:
            raise ModelError(f"invalid Gmsh file: malformed node line {line!r}")
        node_id = _integer(fields[0], "node id")
        if node_id <= 0:
            raise ModelError(f"invalid Gmsh file: node id must be positive, got {node_id}")
        if node_id in node_index:
            raise ModelError(f"invalid Gmsh file: duplicate node id {node_id}")
        point = tuple(_number(token, "coordinate") for token in fields[1:4])
        node_index[node_id] = len(coordinates)
        coordinates.append(point)
    return node_index, coordinates


def _parse_nodes_v41(lines, entities):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $Nodes section")
    header = entries[0].split()
    if len(header) != 4:
        raise ModelError(f"invalid Gmsh file: malformed $Nodes header {entries[0]!r}")
    block_count = _integer(header[0], "node block count")
    total = _integer(header[1], "node count")
    min_tag = _integer(header[2], "minimum node tag")
    max_tag = _integer(header[3], "maximum node tag")
    if block_count < 0 or total < 0:
        raise ModelError("invalid Gmsh file: negative node count")
    if min_tag > max_tag:
        raise ModelError(
            f"invalid Gmsh file: $Nodes tag bounds {min_tag} > {max_tag}")
    node_lines = entries[1:]
    position = 0
    node_index = {}
    coordinates = []
    for _ in range(block_count):
        if position >= len(node_lines):
            raise ModelError("invalid Gmsh file: truncated $Nodes section")
        fields = node_lines[position].split()
        position += 1
        if len(fields) != 4:
            raise ModelError(
                f"invalid Gmsh file: malformed node block header {node_lines[position - 1]!r}")
        entity_dim = _integer(fields[0], "node entity dimension")
        entity_tag = _integer(fields[1], "node entity tag")
        if entity_dim not in (0, 1, 2, 3):
            raise ModelError(
                f"invalid Gmsh file: invalid node entity dimension {entity_dim}")
        if (entity_dim, entity_tag) not in entities:
            raise ModelError(
                "invalid Gmsh file: node block references undeclared entity "
                f"(dimension {entity_dim}, tag {entity_tag})")
        parametric = _integer(fields[2], "parametric flag")
        count = _integer(fields[3], "node block count")
        if parametric != 0:
            raise ModelError("invalid Gmsh file: parametric nodes are not supported")
        if count < 0 or position + 2 * count > len(node_lines):
            raise ModelError("invalid Gmsh file: truncated $Nodes section")
        # MSH 4.1 lists every node tag of the block first, then the
        # coordinates, one node per line.
        tags = []
        seen_tags = set()
        for _ in range(count):
            line = node_lines[position]
            position += 1
            fields = line.split()
            if len(fields) != 1:
                raise ModelError(f"invalid Gmsh file: malformed node tag line {line!r}")
            node_id = _integer(fields[0], "node id")
            if node_id <= 0:
                raise ModelError(f"invalid Gmsh file: node id must be positive, got {node_id}")
            if node_id in node_index or node_id in seen_tags:
                raise ModelError(f"invalid Gmsh file: duplicate node id {node_id}")
            seen_tags.add(node_id)
            tags.append(node_id)
        for node_id in tags:
            line = node_lines[position]
            position += 1
            fields = line.split()
            if len(fields) != 3:
                raise ModelError(f"invalid Gmsh file: malformed coordinate line {line!r}")
            point = tuple(_number(token, "coordinate") for token in fields)
            node_index[node_id] = len(coordinates)
            coordinates.append(point)
    if position != len(node_lines):
        raise ModelError("invalid Gmsh file: unexpected lines at the end of $Nodes")
    if len(coordinates) != total:
        raise ModelError(
            f"invalid Gmsh file: $Nodes declares {total} nodes, got {len(coordinates)}")
    if node_index:
        observed = (min(node_index), max(node_index))
        if observed != (min_tag, max_tag):
            raise ModelError(
                f"invalid Gmsh file: $Nodes tag bounds {min_tag}..{max_tag} "
                f"do not match the parsed tags {observed[0]}..{observed[1]}")
    return node_index, coordinates


def _nodes_from_ids(ids, node_index):
    nodes = []
    for node_id in ids:
        if node_id not in node_index:
            raise ModelError(
                f"invalid Gmsh file: element references unknown node id {node_id}")
        nodes.append(node_index[node_id])
    return tuple(nodes)


def _parse_elements_v22(lines, node_index):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $Elements section")
    header = entries[0].split()
    if len(header) != 1:
        raise ModelError(f"invalid Gmsh file: malformed $Elements header {entries[0]!r}")
    count = _integer(header[0], "element count")
    if count < 0:
        raise ModelError("invalid Gmsh file: negative element count")
    element_lines = entries[1:]
    if len(element_lines) != count:
        raise ModelError(
            f"invalid Gmsh file: $Elements declares {count} elements, got {len(element_lines)}")
    elements = []
    element_ids = set()
    for line in element_lines:
        fields = line.split()
        if len(fields) < 3:
            raise ModelError(f"invalid Gmsh file: malformed element line {line!r}")
        element_id = _integer(fields[0], "element id")
        if element_id <= 0:
            raise ModelError(
                f"invalid Gmsh file: element id must be positive, got {element_id}")
        if element_id in element_ids:
            raise ModelError(f"invalid Gmsh file: duplicate element id {element_id}")
        element_ids.add(element_id)
        element_type = _integer(fields[1], "element type")
        tag_count = _integer(fields[2], "tag count")
        if tag_count < 0:
            raise ModelError("invalid Gmsh file: negative element tag count")
        if element_type not in _NODE_COUNT:
            raise ModelError(
                f"invalid Gmsh file: unsupported Gmsh element type {element_type}")
        node_count = _NODE_COUNT[element_type]
        if len(fields) != 3 + tag_count + node_count:
            raise ModelError(f"invalid Gmsh file: malformed element line {line!r}")
        tags = [_integer(token, "element tag")
                for token in fields[3:3 + tag_count]]
        node_ids = [_integer(token, "node id")
                    for token in fields[3 + tag_count:]]
        nodes = _nodes_from_ids(node_ids, node_index)
        physical_tags = [tags[0]] if tags and tags[0] != 0 else []
        elements.append((element_type, _ELEMENT_DIM[element_type], nodes, physical_tags))
    return elements


def _parse_elements_v41(lines, node_index, entities):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $Elements section")
    header = entries[0].split()
    if len(header) != 4:
        raise ModelError(f"invalid Gmsh file: malformed $Elements header {entries[0]!r}")
    block_count = _integer(header[0], "element block count")
    total = _integer(header[1], "element count")
    min_tag = _integer(header[2], "minimum element tag")
    max_tag = _integer(header[3], "maximum element tag")
    if block_count < 0 or total < 0:
        raise ModelError("invalid Gmsh file: negative element count")
    if min_tag > max_tag:
        raise ModelError(
            f"invalid Gmsh file: $Elements tag bounds {min_tag} > {max_tag}")
    element_lines = entries[1:]
    position = 0
    elements = []
    element_ids = set()
    for _ in range(block_count):
        if position >= len(element_lines):
            raise ModelError("invalid Gmsh file: truncated $Elements section")
        fields = element_lines[position].split()
        position += 1
        if len(fields) != 4:
            raise ModelError(
                f"invalid Gmsh file: malformed element block header {element_lines[position - 1]!r}")
        entity_dim = _integer(fields[0], "element entity dimension")
        entity_tag = _integer(fields[1], "element entity tag")
        element_type = _integer(fields[2], "element type")
        count = _integer(fields[3], "element block count")
        if element_type not in _NODE_COUNT:
            raise ModelError(
                f"invalid Gmsh file: unsupported Gmsh element type {element_type}")
        element_dim = _ELEMENT_DIM[element_type]
        if entity_dim != element_dim:
            raise ModelError(
                f"invalid Gmsh file: element type {element_type} (dimension {element_dim}) "
                f"is on an entity of dimension {entity_dim}")
        if count < 0 or position + count > len(element_lines):
            raise ModelError("invalid Gmsh file: truncated $Elements section")
        if (entity_dim, entity_tag) not in entities:
            raise ModelError(
                f"invalid Gmsh file: element block references undeclared entity "
                f"(dimension {entity_dim}, tag {entity_tag})")
        physical_tags = [tag for tag in entities[(entity_dim, entity_tag)]
                         if tag != 0]
        node_count = _NODE_COUNT[element_type]
        for _ in range(count):
            line = element_lines[position]
            position += 1
            fields = line.split()
            if len(fields) != 1 + node_count:
                raise ModelError(f"invalid Gmsh file: malformed element line {line!r}")
            element_id = _integer(fields[0], "element id")
            if element_id <= 0:
                raise ModelError(
                    f"invalid Gmsh file: element id must be positive, got {element_id}")
            if element_id in element_ids:
                raise ModelError(f"invalid Gmsh file: duplicate element id {element_id}")
            element_ids.add(element_id)
            node_ids = [_integer(token, "node id") for token in fields[1:]]
            nodes = _nodes_from_ids(node_ids, node_index)
            elements.append((element_type, element_dim, nodes, list(physical_tags)))
    if position != len(element_lines):
        raise ModelError("invalid Gmsh file: unexpected lines at the end of $Elements")
    if len(elements) != total:
        raise ModelError(
            f"invalid Gmsh file: $Elements declares {total} elements, got {len(elements)}")
    if element_ids:
        observed = (min(element_ids), max(element_ids))
        if observed != (min_tag, max_tag):
            raise ModelError(
                f"invalid Gmsh file: $Elements tag bounds {min_tag}..{max_tag} "
                f"do not match the parsed tags {observed[0]}..{observed[1]}")
    return elements
