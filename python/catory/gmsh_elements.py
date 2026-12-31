"""Read-only ASCII Gmsh .msh v2.2/v4.1 reader for higher-order elements.

Supported element types and Catory conventions:

* ``Q4`` (Gmsh type 3, 4 nodes): ``MeshQ4`` counter-clockwise vertices.
* ``H8`` (Gmsh type 5, 8 nodes): ``MeshH8`` bottom face counter-clockwise then
  the matching top face.
* ``T6`` (Gmsh type 9, 6 nodes): ``MeshT6`` vertices followed by edge
  midpoints ``m01, m12, m20``.
* ``Q8`` (Gmsh type 16, 8 nodes): ``MeshQ8`` vertices followed by edge
  midpoints ``m01, m12, m23, m30``.
* ``T10`` (Gmsh type 11, 10 nodes): ``MeshT10`` vertices followed by edge
  midpoints ``m01, m12, m20, m03, m13, m23``.  Gmsh writes the last two
  midpoints in the opposite order (Gmsh nodes 8 and 9 are ``m23`` and
  ``m13``), so the reader swaps them while converting to Catory ordering.

Only nodes referenced by target-dimension elements are kept, compacted in
ascending Gmsh node-id order, and the connectivity is remapped accordingly.
Lower-dimensional physical groups are returned as sorted unique 0-based node
indices into that compacted mesh; target-dimension physical groups are
returned as sorted unique 0-based element indices in file encounter order.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
import math
import os
import re
import stat

from .errors import ModelError
from .h8 import MeshH8
from .q4 import MeshQ4
from .q8 import MeshQ8
from .t10 import MeshT10
from .t6 import MeshT6

_SUPPORTED_VERSIONS = ("2.2", "4.1")
_MAX_FILE_BYTES = 64 * 1024 * 1024
_MAX_NODES = 1_000_000
_MAX_ELEMENTS = 1_000_000
_MAX_PHYSICAL_TAGS_PER_ENTITY = 1024
MAX_GROUP_MEMBERSHIPS = 2_000_000
_MAX_INT_DIGITS = 18
_DIAGNOSTIC_LIMIT = 24
_Z_2D_TOLERANCE = 1e-12
_PHYSICAL_NAME = re.compile(r'^\s*(-?\d+)\s+(-?\d+)\s+"(.*)"\s*$')

# Gmsh element type -> (dimension, node count).
_ELEMENT_INFO = {
    1: (1, 2),    # Line
    2: (2, 3),    # Triangle
    3: (2, 4),    # Quadrangle
    4: (3, 4),    # Tetrahedron
    5: (3, 8),    # Hexahedron
    6: (3, 6),    # Prism
    7: (3, 5),    # Pyramid
    8: (1, 3),    # 3-node line
    9: (2, 6),    # 6-node triangle
    10: (2, 9),   # 9-node quadrangle
    11: (3, 10),  # 10-node tetrahedron
    12: (3, 27),  # 27-node hexahedron
    13: (3, 18),  # 18-node prism
    14: (3, 14),  # 14-node pyramid
    15: (0, 1),   # Point
    16: (2, 8),   # 8-node quadrangle
    17: (3, 20),  # 20-node hexahedron
    18: (3, 15),  # 15-node prism
    19: (3, 13),  # 13-node pyramid
}


@dataclass(frozen=True)
class _TargetSpec:
    name: str
    gmsh_type: int
    dimension: int
    node_count: int
    mesh_class: type
    permutation: tuple[int, ...]


_TARGETS = {
    "Q4": _TargetSpec("Q4", 3, 2, 4, MeshQ4, (0, 1, 2, 3)),
    "H8": _TargetSpec("H8", 5, 3, 8, MeshH8, (0, 1, 2, 3, 4, 5, 6, 7)),
    "T6": _TargetSpec("T6", 9, 2, 6, MeshT6, (0, 1, 2, 3, 4, 5)),
    "Q8": _TargetSpec("Q8", 16, 2, 8, MeshQ8, (0, 1, 2, 3, 4, 5, 6, 7)),
    # Gmsh T10 node 8 is m23 and node 9 is m13; Catory expects m13 then m23.
    "T10": _TargetSpec(
        "T10", 11, 3, 10, MeshT10,
        (0, 1, 2, 3, 4, 5, 6, 7, 9, 8)),
}


@dataclass(frozen=True)
class GmshHigherOrderMesh:
    """Result of reading one higher-order Gmsh mesh.

    ``element_type`` is one of ``"Q4"``, ``"H8"``, ``"T6"``, ``"Q8"`` or
    ``"T10"``.  ``cell_groups`` maps target-dimension physical names (or
    numeric tags when no name is declared) to sorted unique 0-based element
    indices.  ``boundary_node_groups`` maps lower-dimensional physical names
    to sorted unique 0-based node indices in ``mesh.points``.
    """

    mesh: object
    element_type: str
    cell_groups: dict[str, tuple[int, ...]]
    boundary_node_groups: dict[str, tuple[int, ...]]

    def to_dict(self):
        """Return a strictly JSON-serialisable summary dictionary."""
        points = self.mesh.points
        dimension = len(points[0]) if points else 0
        return {
            "element_type": self.element_type,
            "mesh_type": type(self.mesh).__name__,
            "dimension": dimension,
            "n_nodes": len(points),
            "n_elements": len(self.mesh.cells),
            "cell_groups": {
                name: list(indices)
                for name, indices in sorted(self.cell_groups.items())
            },
            "boundary_node_groups": {
                name: list(nodes)
                for name, nodes in sorted(self.boundary_node_groups.items())
            },
        }


@dataclass(frozen=True)
class _RawElement:
    element_id: int
    element_type: int
    dimension: int
    node_ids: tuple[int, ...]
    physical_tags: tuple[int, ...]


def read_gmsh_q4(path):
    """Read a Q4 (Gmsh type 3) mesh as a `GmshHigherOrderMesh`."""
    return _read_higher_order(path, _TARGETS["Q4"])


def read_gmsh_h8(path):
    """Read an H8 (Gmsh type 5) mesh as a `GmshHigherOrderMesh`."""
    return _read_higher_order(path, _TARGETS["H8"])


def read_gmsh_t6(path):
    """Read a T6 (Gmsh type 9) mesh as a `GmshHigherOrderMesh`."""
    return _read_higher_order(path, _TARGETS["T6"])


def read_gmsh_q8(path):
    """Read a Q8 (Gmsh type 16) mesh as a `GmshHigherOrderMesh`."""
    return _read_higher_order(path, _TARGETS["Q8"])


def read_gmsh_t10(path):
    """Read a T10 (Gmsh type 11) mesh as a `GmshHigherOrderMesh`."""
    return _read_higher_order(path, _TARGETS["T10"])


def _read_higher_order(path, target):
    text = _read_text_secure(path)
    sections = _read_sections(text)
    if "MeshFormat" not in sections:
        raise ModelError("invalid Gmsh file: missing $MeshFormat section")
    version = _parse_mesh_format(sections["MeshFormat"])
    for required in ("Nodes", "Elements"):
        if required not in sections:
            raise ModelError(
                f"invalid Gmsh file: missing ${required} section")
    if "Periodic" in sections:
        raise ModelError(
            "invalid Gmsh file: periodic entities are not supported")

    physical_names = {}
    if "PhysicalNames" in sections:
        physical_names = _parse_physical_names(sections["PhysicalNames"])
    if version == "4.1" and "Entities" not in sections:
        raise ModelError(
            "invalid Gmsh file: format 4.1 requires an $Entities section "
            "to resolve physical groups")
    entities = {}
    if "Entities" in sections:
        entities = _parse_entities(sections["Entities"])

    if version == "2.2":
        node_index, coordinates = _parse_nodes_v22(sections["Nodes"])
        raw_elements = _parse_elements_v22(
            sections["Elements"], node_index)
    else:
        node_index, coordinates = _parse_nodes_v41(
            sections["Nodes"], entities)
        raw_elements = _parse_elements_v41(
            sections["Elements"], node_index, entities)
    if not node_index:
        raise ModelError("invalid Gmsh file: $Nodes contains no node")

    cells_raw = []
    boundary_elements = []
    seen_cells = set()
    for element in raw_elements:
        if element.element_type == target.gmsh_type:
            key = tuple(sorted(element.node_ids))
            if key in seen_cells:
                raise ModelError(
                    f"invalid Gmsh file: duplicate cell {element.node_ids} "
                    "(overlapping physical groups on the same element are "
                    "not supported)")
            seen_cells.add(key)
            cells_raw.append(element)
        elif element.dimension < target.dimension:
            boundary_elements.append(element)
        else:
            raise ModelError(
                f"invalid Gmsh file: unsupported Gmsh element type "
                f"{element.element_type} (dimension {element.dimension}) "
                f"for a {target.name} mesh")
    if not cells_raw:
        raise ModelError(
            f"invalid Gmsh file: the mesh has no {target.name} element "
            f"(no Gmsh type {target.gmsh_type} element)")

    if target.dimension == 2:
        for node_id, point in coordinates.items():
            if abs(point[2]) > _Z_2D_TOLERANCE:
                raise ModelError(
                    f"invalid Gmsh file: non-zero z coordinate {point[2]!r} "
                    f"on 2D node {node_id} (must satisfy abs(z) <= "
                    f"{_Z_2D_TOLERANCE!r})")

    kept_ids = sorted({
        node_id
        for element in cells_raw
        for node_id in element.node_ids
    })
    remap = {node_id: index for index, node_id in enumerate(kept_ids)}
    if target.dimension == 2:
        points = tuple(
            (coordinates[node_id][0], coordinates[node_id][1])
            for node_id in kept_ids)
    else:
        points = tuple(coordinates[node_id] for node_id in kept_ids)

    cells = []
    for element in cells_raw:
        mapped = tuple(remap[node_id] for node_id in element.node_ids)
        cells.append(tuple(mapped[index] for index in target.permutation))

    contributors = {}

    def resolve_name(tag, dimension):
        name = physical_names.get((dimension, tag), str(tag))
        contributors.setdefault((dimension, name), set()).add(tag)
        return name

    membership_ops = 0

    def account_memberships(amount=1):
        nonlocal membership_ops
        membership_ops += amount
        if membership_ops > MAX_GROUP_MEMBERSHIPS:
            raise ModelError(
                "invalid Gmsh file: physical group membership limit "
                f"exceeded ({MAX_GROUP_MEMBERSHIPS})")

    cell_members = {}
    for index, element in enumerate(cells_raw):
        for tag in element.physical_tags:
            if tag == 0:
                continue
            account_memberships()
            name = resolve_name(tag, target.dimension)
            cell_members.setdefault(name, []).append(index)

    boundary_sets = {}
    for element in boundary_elements:
        tags = [tag for tag in element.physical_tags if tag != 0]
        if not tags:
            continue
        mapped_nodes = []
        for node_id in element.node_ids:
            if node_id not in remap:
                raise ModelError(
                    f"invalid Gmsh file: boundary element references node "
                    f"{node_id} that is not used by any {target.name} element")
            mapped_nodes.append(remap[node_id])
        for tag in tags:
            account_memberships(len(mapped_nodes))
            name = resolve_name(tag, element.dimension)
            boundary_sets.setdefault(name, set()).update(mapped_nodes)

    for (dimension, name), tags in sorted(contributors.items()):
        if len(tags) > 1:
            raise ModelError(
                f"invalid Gmsh file: physical name {_clip_repr(name)} at dimension "
                f"{dimension} matches distinct physical tags {_clip(sorted(tags))}")

    cell_groups = {
        name: tuple(sorted(set(indices)))
        for name, indices in sorted(cell_members.items())
        if indices
    }
    boundary_groups = {
        name: tuple(sorted(nodes))
        for name, nodes in sorted(boundary_sets.items())
        if nodes
    }
    collisions = sorted(set(cell_groups) & set(boundary_groups))
    if collisions:
        raise ModelError(
            f"invalid Gmsh file: name {_clip_repr(collisions[0])} is used for both "
            "a boundary group and a cell group")

    mesh = target.mesh_class(points=points, cells=tuple(cells))
    return GmshHigherOrderMesh(
        mesh=mesh,
        element_type=target.name,
        cell_groups=cell_groups,
        boundary_node_groups=boundary_groups,
    )


def _read_text_secure(path):
    try:
        raw_path = os.fspath(path)
    except TypeError:
        raise ModelError(
            f"cannot read Gmsh mesh {path!r}: path must be a filesystem "
            "path") from None
    if isinstance(raw_path, bytes):
        try:
            raw_path = os.fsdecode(raw_path)
        except (UnicodeDecodeError, ValueError):
            raise ModelError(
                "invalid Gmsh mesh path: undecodable path") from None
    if not isinstance(raw_path, str):
        raise ModelError(
            f"cannot read Gmsh mesh {path!r}: path must be a string path")
    if not raw_path:
        raise ModelError("invalid Gmsh mesh path: empty path")
    if raw_path.startswith("//"):
        raise ModelError(
            "invalid Gmsh mesh path: '//' prefix is not allowed")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in raw_path):
        raise ModelError(
            "invalid Gmsh mesh path: NUL or control character is not "
            "allowed")

    flags = os.O_RDONLY
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(raw_path, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ModelError(
                "refusing to read Gmsh mesh through a symbolic link") from None
        raise ModelError(
            f"cannot read Gmsh mesh {raw_path!r}: {error.strerror}") from None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ModelError(
                f"refusing to read non-regular Gmsh mesh file "
                f"{raw_path!r} (only regular files are supported)")
        if info.st_size > _MAX_FILE_BYTES:
            raise ModelError(
                f"Gmsh mesh file is too large ({info.st_size} bytes, "
                f"limit {_MAX_FILE_BYTES} bytes)")
        chunks = []
        total = 0
        while True:
            try:
                chunk = os.read(descriptor, 1 << 20)
            except OSError as error:
                raise ModelError(
                    f"cannot read Gmsh mesh {raw_path!r}: "
                    f"{error.strerror}") from None
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_FILE_BYTES:
                raise ModelError(
                    f"Gmsh mesh file exceeds the {_MAX_FILE_BYTES} byte "
                    "limit")
            chunks.append(chunk)
    finally:
        os.close(descriptor)
    data = b"".join(chunks)
    if b"\x00" in data:
        raise ModelError(
            "binary .msh files are not supported (ASCII only)")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ModelError(
            "binary or non-UTF-8 .msh files are not supported (ASCII only)"
        ) from None
    if text.startswith("\ufeff"):
        text = text[1:]
    return text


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
                f"invalid Gmsh file: unexpected line outside a section: "
                f"{_clip_repr(lines[index])}")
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
            raise ModelError(
                f"invalid Gmsh file: missing {_clip(end)} for section "
                f"${_clip(name)}")
        if name in sections:
            raise ModelError(
                f"invalid Gmsh file: duplicate section ${_clip(name)}")
        sections[name] = body
        index += 1
    return sections


def _clip(value, limit=_DIAGNOSTIC_LIMIT):
    """Return a bounded diagnostic excerpt of a raw file string."""
    text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _clip_repr(value, limit=_DIAGNOSTIC_LIMIT):
    return repr(_clip(value, limit))


def _integer(token, what):
    if not isinstance(token, str):
        raise ModelError(f"invalid Gmsh file: expected an integer for {what}")
    if len(token.lstrip("+-")) > _MAX_INT_DIGITS:
        raise ModelError(
            f"invalid Gmsh file: integer token for {what} exceeds "
            f"{_MAX_INT_DIGITS} digits")
    try:
        if not token.isascii() or "_" in token:
            raise ValueError
        value = int(token)
    except (TypeError, ValueError):
        raise ModelError(
            f"invalid Gmsh file: expected an integer for {what}, got "
            f"{_clip_repr(token)}") from None
    return value


def _number(token, what):
    try:
        if not token.isascii() or "_" in token or len(token) > 64:
            raise ValueError
        value = float(token)
    except (TypeError, ValueError):
        raise ModelError(
            f"invalid Gmsh file: expected a number for {what}, got "
            f"{_clip_repr(token)}") from None
    if not math.isfinite(value):
        raise ModelError(
            f"invalid Gmsh file: non-finite {what} {_clip_repr(token)}")
    return value


def _parse_mesh_format(lines):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $MeshFormat section")
    fields = entries[0].split()
    if len(entries) != 1 or len(fields) != 3:
        raise ModelError(
            "invalid Gmsh file: malformed $MeshFormat line "
            f"{_clip_repr(entries[0])}")
    version = fields[0]
    if version not in _SUPPORTED_VERSIONS:
        raise ModelError(
            f"unsupported Gmsh format version {_clip_repr(version)} "
            f"(supported versions: {', '.join(_SUPPORTED_VERSIONS)})")
    file_type = fields[1]
    if file_type != "0":
        raise ModelError(
            "binary .msh files are not supported "
            f"(file-type {_clip_repr(file_type)}, ASCII only)")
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
            f"invalid Gmsh file: malformed $PhysicalNames header "
            f"{_clip_repr(entries[0])}")
    count = _integer(header[0], "physical name count")
    if count < 0:
        raise ModelError(
            "invalid Gmsh file: negative physical name count")
    lines = entries[1:]
    if len(lines) != count:
        raise ModelError(
            f"invalid Gmsh file: $PhysicalNames declares {count} names, "
            f"got {len(lines)}")
    names = {}
    for line in lines:
        found = _PHYSICAL_NAME.match(line)
        if not found:
            raise ModelError(
                "invalid Gmsh file: malformed physical name line "
                f"{_clip_repr(line)}")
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
                f"invalid Gmsh file: duplicate physical name for dim {dim} "
                f"tag {tag}")
        names[key] = name
    return names


def _entity_physical_tags(tokens, entity_tag):
    if len(tokens) > _MAX_PHYSICAL_TAGS_PER_ENTITY:
        raise ModelError(
            "invalid Gmsh file: too many physical tags on entity "
            f"{_clip(entity_tag)}")
    tags = []
    seen = set()
    for token in tokens:
        tag = _integer(token, "physical tag")
        if tag in seen:
            raise ModelError(
                "invalid Gmsh file: duplicate physical tag on entity "
                f"{_clip(entity_tag)}")
        seen.add(tag)
        tags.append(tag)
    return tags


def _parse_entities(lines):
    entries = _nonempty(lines)
    if not entries:
        return {}
    header = entries[0].split()
    if len(header) != 4:
        raise ModelError(
            "invalid Gmsh file: malformed $Entities header "
            f"{_clip_repr(entries[0])}")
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
        line = lines[position]
        fields = line.split()
        position += 1
        if len(fields) < 5:
            raise ModelError(
                "invalid Gmsh file: malformed point entity line "
                f"{_clip_repr(line)}")
        tag = _integer(fields[0], "point entity tag")
        if (0, tag) in entities:
            raise ModelError(
                f"invalid Gmsh file: duplicate entity (dimension 0, "
                f"tag {tag})")
        for token in fields[1:4]:
            _number(token, "entity coordinate")
        number = _integer(fields[4], "physical tag count")
        if number < 0 or len(fields) != 5 + number:
            raise ModelError(
                "invalid Gmsh file: malformed point entity line "
                f"{_clip_repr(line)}")
        entities[(0, tag)] = _entity_physical_tags(
            fields[5:5 + number], tag)
    for dim, count in ((1, counts[1]), (2, counts[2]), (3, counts[3])):
        bound_name = {1: "point", 2: "curve", 3: "surface"}[dim]
        for _ in range(count):
            line = lines[position]
            fields = line.split()
            position += 1
            if len(fields) < 8:
                raise ModelError(
                    f"invalid Gmsh file: malformed dimension {dim} entity "
                    f"line {_clip_repr(line)}")
            tag = _integer(fields[0], "entity tag")
            if (dim, tag) in entities:
                raise ModelError(
                    f"invalid Gmsh file: duplicate entity (dimension {dim}, "
                    f"tag {tag})")
            for token in fields[1:7]:
                _number(token, "entity bound")
            number = _integer(fields[7], "physical tag count")
            if number < 0:
                raise ModelError(
                    f"invalid Gmsh file: malformed dimension {dim} entity "
                    f"line {_clip_repr(line)}")
            if len(fields) <= 8 + number:
                raise ModelError(
                    f"invalid Gmsh file: dimension {dim} entity {tag} lacks "
                    f"its bounding {bound_name} count")
            bounding = _integer(
                fields[8 + number], f"bounding {bound_name} count")
            if bounding < 0 or len(fields) != 9 + number + bounding:
                raise ModelError(
                    f"invalid Gmsh file: malformed dimension {dim} entity "
                    f"line {_clip_repr(line)}")
            for token in fields[9 + number:]:
                _integer(token, f"bounding {bound_name} tag")
            entities[(dim, tag)] = _entity_physical_tags(
                fields[8:8 + number], tag)
    return entities


def _parse_nodes_v22(lines):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $Nodes section")
    header = entries[0].split()
    if len(header) != 1:
        raise ModelError(
            f"invalid Gmsh file: malformed $Nodes header {_clip_repr(entries[0])}")
    count = _integer(header[0], "node count")
    if count < 0:
        raise ModelError("invalid Gmsh file: negative node count")
    if count > _MAX_NODES:
        raise ModelError(
            f"invalid Gmsh file: node count {count} exceeds the limit "
            f"{_MAX_NODES}")
    node_lines = entries[1:]
    if len(node_lines) != count:
        raise ModelError(
            f"invalid Gmsh file: $Nodes declares {count} nodes, got "
            f"{len(node_lines)}")
    node_index = {}
    for line in node_lines:
        fields = line.split()
        if len(fields) != 4:
            raise ModelError(
                f"invalid Gmsh file: malformed node line {_clip_repr(line)}")
        node_id = _integer(fields[0], "node id")
        if node_id <= 0:
            raise ModelError(
                f"invalid Gmsh file: node id must be positive, got {node_id}")
        if node_id in node_index:
            raise ModelError(
                f"invalid Gmsh file: duplicate node id {node_id}")
        point = tuple(
            _number(token, "coordinate") for token in fields[1:4])
        node_index[node_id] = point
    return node_index, node_index


def _parse_nodes_v41(lines, entities):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $Nodes section")
    header = entries[0].split()
    if len(header) != 4:
        raise ModelError(
            f"invalid Gmsh file: malformed $Nodes header {_clip_repr(entries[0])}")
    block_count = _integer(header[0], "node block count")
    total = _integer(header[1], "node count")
    min_tag = _integer(header[2], "minimum node tag")
    max_tag = _integer(header[3], "maximum node tag")
    if block_count < 0 or total < 0:
        raise ModelError("invalid Gmsh file: negative node count")
    if total > _MAX_NODES:
        raise ModelError(
            f"invalid Gmsh file: node count {total} exceeds the limit "
            f"{_MAX_NODES}")
    if block_count > _MAX_NODES:
        raise ModelError(
            f"invalid Gmsh file: node block count {block_count} exceeds the "
            f"limit {_MAX_NODES}")
    if min_tag > max_tag:
        raise ModelError(
            f"invalid Gmsh file: $Nodes tag bounds {min_tag} > {max_tag}")
    node_lines = entries[1:]
    position = 0
    node_index = {}
    for _ in range(block_count):
        if position >= len(node_lines):
            raise ModelError("invalid Gmsh file: truncated $Nodes section")
        fields = node_lines[position].split()
        position += 1
        if len(fields) != 4:
            raise ModelError(
                f"invalid Gmsh file: malformed node block header "
                f"{_clip_repr(node_lines[position - 1])}")
        entity_dim = _integer(fields[0], "node entity dimension")
        entity_tag = _integer(fields[1], "node entity tag")
        if entity_dim not in (0, 1, 2, 3):
            raise ModelError(
                f"invalid Gmsh file: invalid node entity dimension "
                f"{entity_dim}")
        if (entity_dim, entity_tag) not in entities:
            raise ModelError(
                "invalid Gmsh file: node block references undeclared entity "
                f"(dimension {entity_dim}, tag {entity_tag})")
        parametric = _integer(fields[2], "parametric flag")
        count = _integer(fields[3], "node block count")
        if parametric != 0:
            raise ModelError(
                "invalid Gmsh file: parametric nodes are not supported")
        if count < 0 or position + 2 * count > len(node_lines):
            raise ModelError("invalid Gmsh file: truncated $Nodes section")
        tags = []
        seen_tags = set()
        for _ in range(count):
            line = node_lines[position]
            position += 1
            fields = line.split()
            if len(fields) != 1:
                raise ModelError(
                    f"invalid Gmsh file: malformed node tag line {_clip_repr(line)}")
            node_id = _integer(fields[0], "node id")
            if node_id <= 0:
                raise ModelError(
                    f"invalid Gmsh file: node id must be positive, got "
                    f"{node_id}")
            if node_id in node_index or node_id in seen_tags:
                raise ModelError(
                    f"invalid Gmsh file: duplicate node id {node_id}")
            seen_tags.add(node_id)
            tags.append(node_id)
        for node_id in tags:
            line = node_lines[position]
            position += 1
            fields = line.split()
            if len(fields) != 3:
                raise ModelError(
                    f"invalid Gmsh file: malformed coordinate line {_clip_repr(line)}")
            point = tuple(
                _number(token, "coordinate") for token in fields)
            node_index[node_id] = point
    if position != len(node_lines):
        raise ModelError(
            "invalid Gmsh file: unexpected lines at the end of $Nodes")
    if len(node_index) != total:
        raise ModelError(
            f"invalid Gmsh file: $Nodes declares {total} nodes, got "
            f"{len(node_index)}")
    if node_index:
        observed = (min(node_index), max(node_index))
        if observed != (min_tag, max_tag):
            raise ModelError(
                f"invalid Gmsh file: $Nodes tag bounds {min_tag}..{max_tag} "
                f"do not match the parsed tags {observed[0]}..{observed[1]}")
    return node_index, node_index


def _node_ids(ids, node_index):
    for node_id in ids:
        if node_id not in node_index:
            raise ModelError(
                f"invalid Gmsh file: element references unknown node id "
                f"{node_id}")
    if len(set(ids)) != len(ids):
        raise ModelError(
            f"invalid Gmsh file: element contains duplicate node ids "
            f"{list(ids)}")
    return tuple(ids)


def _parse_elements_v22(lines, node_index):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $Elements section")
    header = entries[0].split()
    if len(header) != 1:
        raise ModelError(
            f"invalid Gmsh file: malformed $Elements header {_clip_repr(entries[0])}")
    count = _integer(header[0], "element count")
    if count < 0:
        raise ModelError("invalid Gmsh file: negative element count")
    if count > _MAX_ELEMENTS:
        raise ModelError(
            f"invalid Gmsh file: element count {count} exceeds the limit "
            f"{_MAX_ELEMENTS}")
    element_lines = entries[1:]
    if len(element_lines) != count:
        raise ModelError(
            f"invalid Gmsh file: $Elements declares {count} elements, got "
            f"{len(element_lines)}")
    elements = []
    element_ids = set()
    for line in element_lines:
        fields = line.split()
        if len(fields) < 3:
            raise ModelError(
                f"invalid Gmsh file: malformed element line {_clip_repr(line)}")
        element_id = _integer(fields[0], "element id")
        if element_id <= 0:
            raise ModelError(
                f"invalid Gmsh file: element id must be positive, got "
                f"{element_id}")
        if element_id in element_ids:
            raise ModelError(
                f"invalid Gmsh file: duplicate element id {element_id}")
        element_ids.add(element_id)
        element_type = _integer(fields[1], "element type")
        tag_count = _integer(fields[2], "tag count")
        if tag_count < 0:
            raise ModelError(
                "invalid Gmsh file: negative element tag count")
        if element_type not in _ELEMENT_INFO:
            raise ModelError(
                f"invalid Gmsh file: unsupported Gmsh element type "
                f"{element_type}")
        dimension, node_count = _ELEMENT_INFO[element_type]
        if len(fields) != 3 + tag_count + node_count:
            raise ModelError(
                f"invalid Gmsh file: malformed element line {_clip_repr(line)}")
        tags = [
            _integer(token, "element tag")
            for token in fields[3:3 + tag_count]
        ]
        node_ids = _node_ids(
            tuple(_integer(token, "node id")
                  for token in fields[3 + tag_count:]),
            node_index)
        physical_tags = (tags[0],) if tags and tags[0] != 0 else ()
        elements.append(_RawElement(
            element_id=element_id,
            element_type=element_type,
            dimension=dimension,
            node_ids=node_ids,
            physical_tags=physical_tags,
        ))
    return elements


def _parse_elements_v41(lines, node_index, entities):
    entries = _nonempty(lines)
    if not entries:
        raise ModelError("invalid Gmsh file: empty $Elements section")
    header = entries[0].split()
    if len(header) != 4:
        raise ModelError(
            f"invalid Gmsh file: malformed $Elements header {_clip_repr(entries[0])}")
    block_count = _integer(header[0], "element block count")
    total = _integer(header[1], "element count")
    min_tag = _integer(header[2], "minimum element tag")
    max_tag = _integer(header[3], "maximum element tag")
    if block_count < 0 or total < 0:
        raise ModelError("invalid Gmsh file: negative element count")
    if total > _MAX_ELEMENTS:
        raise ModelError(
            f"invalid Gmsh file: element count {total} exceeds the limit "
            f"{_MAX_ELEMENTS}")
    if block_count > _MAX_ELEMENTS:
        raise ModelError(
            f"invalid Gmsh file: element block count {block_count} exceeds "
            f"the limit {_MAX_ELEMENTS}")
    if min_tag > max_tag:
        raise ModelError(
            f"invalid Gmsh file: $Elements tag bounds {min_tag} > {max_tag}")
    element_lines = entries[1:]
    position = 0
    elements = []
    element_ids = set()
    for _ in range(block_count):
        if position >= len(element_lines):
            raise ModelError(
                "invalid Gmsh file: truncated $Elements section")
        line = element_lines[position]
        fields = line.split()
        position += 1
        if len(fields) != 4:
            raise ModelError(
                f"invalid Gmsh file: malformed element block header "
                f"{_clip_repr(line)}")
        entity_dim = _integer(fields[0], "element entity dimension")
        entity_tag = _integer(fields[1], "element entity tag")
        element_type = _integer(fields[2], "element type")
        count = _integer(fields[3], "element block count")
        if element_type not in _ELEMENT_INFO:
            raise ModelError(
                f"invalid Gmsh file: unsupported Gmsh element type "
                f"{element_type}")
        dimension, node_count = _ELEMENT_INFO[element_type]
        if entity_dim != dimension:
            raise ModelError(
                f"invalid Gmsh file: element type {element_type} "
                f"(dimension {dimension}) is on an entity of dimension "
                f"{entity_dim}")
        if count < 0 or position + count > len(element_lines):
            raise ModelError(
                "invalid Gmsh file: truncated $Elements section")
        if (entity_dim, entity_tag) not in entities:
            raise ModelError(
                "invalid Gmsh file: element block references undeclared "
                f"entity (dimension {entity_dim}, tag {entity_tag})")
        physical_tags = tuple(
            tag for tag in entities[(entity_dim, entity_tag)]
            if tag != 0)
        for _ in range(count):
            line = element_lines[position]
            position += 1
            fields = line.split()
            if len(fields) != 1 + node_count:
                raise ModelError(
                    f"invalid Gmsh file: malformed element line {_clip_repr(line)}")
            element_id = _integer(fields[0], "element id")
            if element_id <= 0:
                raise ModelError(
                    f"invalid Gmsh file: element id must be positive, got "
                    f"{element_id}")
            if element_id in element_ids:
                raise ModelError(
                    f"invalid Gmsh file: duplicate element id {element_id}")
            element_ids.add(element_id)
            node_ids = _node_ids(
                tuple(_integer(token, "node id") for token in fields[1:]),
                node_index)
            elements.append(_RawElement(
                element_id=element_id,
                element_type=element_type,
                dimension=dimension,
                node_ids=node_ids,
                physical_tags=physical_tags,
            ))
    if position != len(element_lines):
        raise ModelError(
            "invalid Gmsh file: unexpected lines at the end of $Elements")
    if len(elements) != total:
        raise ModelError(
            f"invalid Gmsh file: $Elements declares {total} elements, got "
            f"{len(elements)}")
    if element_ids:
        observed = (min(element_ids), max(element_ids))
        if observed != (min_tag, max_tag):
            raise ModelError(
                f"invalid Gmsh file: $Elements tag bounds "
                f"{min_tag}..{max_tag} do not match the parsed tags "
                f"{observed[0]}..{observed[1]}")
    return elements
