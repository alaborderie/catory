"""GLB 2.0 scientifique minimal, sans dépendance hors bibliothèque standard.

Le module ne calcule aucune mécanique : il reçoit des positions réelles en
mètres déjà déformées et amplifiées, extrait la surface triangulée extérieure
d'un maillage tétraédrique Catory et écrit/relit des GLB glTF 2.0 déterministes.

Conventions :
- unités : mètres ;
- repère glTF droitier Y-haut : (X, Y, Z)_gltf = (x, z, -y)_catory, de
  déterminant +1 (rotation propre) ;
- positions et cibles de morphing : float32 (composante 5126, VEC3) ;
- indices : uint32 (composante 5125, SCALAR), triangles orientés vers
  l'extérieur.
"""

import json
import math
import struct

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
JSON_CHUNK_TYPE = 0x4E4F534A
BIN_CHUNK_TYPE = 0x004E4942
FLOAT = 5126
UNSIGNED_INT = 5125
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963

# Faces locales d'un tétraèdre (a, b, c, d), avec le sommet opposé associé.
_TET_FACES = (
    ((0, 1, 2), 3),
    ((0, 1, 3), 2),
    ((0, 2, 3), 1),
    ((1, 2, 3), 0),
)


class GlbError(ValueError):
    """GLB ou maillage non conforme."""


def to_gltf(point):
    """Convertit un point/vecteur Catory (x, y, z) vers glTF (x, z, -y)."""
    x, y, z = point
    return (float(x), float(z), -float(y))


def from_gltf(point):
    """Inverse exacte de to_gltf : (X, Y, Z)_gltf -> (x, y, z)_catory."""
    x, y, z = point
    return (float(x), -float(z), float(y))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return math.sqrt(_dot(a, a))


def signed_volume(points, triangles):
    """Volume signé par le théorème de la divergence : positif si extérieur."""
    total = 0.0
    for i, j, k in triangles:
        total += _dot(points[i], _cross(points[j], points[k]))
    return total / 6.0


def tet_volume(points, cell):
    a, b, c, d = cell
    return _dot(_sub(points[b], points[a]),
                _cross(_sub(points[c], points[a]),
                       _sub(points[d], points[a]))) / 6.0


def surface_mesh(points, cells):
    """Extrait la peau triangulée extérieure d'un maillage de tétraèdres.

    Retourne `(node_indices, triangles, volume_reference_m3)` où
    `node_indices[k]` est l'indice Catory du sommet local `k` et
    `triangles` contient des triplets locaux orientés vers l'extérieur
    (normale sortante vérifiée face au sommet opposé de chaque tétraèdre).
    Lève GlbError pour un maillage non fini, dégénéré, non conforme ou une
    face partagée par plus de deux tétraèdres.
    """
    if not points or not cells:
        raise GlbError("maillage vide")
    clean_points = []
    for index, point in enumerate(points):
        if len(point) != 3:
            raise GlbError(f"nœud {index} sans trois coordonnées")
        converted = tuple(float(value) for value in point)
        if not all(math.isfinite(value) for value in converted):
            raise GlbError(f"nœud {index} non fini")
        clean_points.append(converted)

    node_count = len(clean_points)
    faces = {}
    seen_faces = {}
    total_volume = 0.0
    for cell_index, cell in enumerate(cells):
        if len(cell) != 4:
            raise GlbError(f"cellule {cell_index} non tétraédrique")
        if any(isinstance(node, bool) or not isinstance(node, int)
               for node in cell):
            raise GlbError(f"cellule {cell_index} : indice non entier")
        if len(set(cell)) != 4 or any(
                node < 0 or node >= node_count for node in cell):
            raise GlbError(f"cellule {cell_index} : indices invalides")
        volume = tet_volume(clean_points, cell)
        if not math.isfinite(volume) or volume == 0.0:
            raise GlbError(f"cellule {cell_index} de volume nul")
        total_volume += abs(volume)
        for local_face, opposite in _TET_FACES:
            i, j, k = (cell[index] for index in local_face)
            opposite_node = cell[opposite]
            pi, pj, pk = clean_points[i], clean_points[j], clean_points[k]
            normal = _cross(_sub(pj, pi), _sub(pk, pi))
            if _dot(normal, _sub(clean_points[opposite_node], pi)) > 0.0:
                j, k = k, j
            key = tuple(sorted((i, j, k)))
            seen_faces[key] = seen_faces.get(key, 0) + 1
            if seen_faces[key] > 2:
                raise GlbError(
                    f"face {key} partagée par plus de deux tétraèdres")
            if seen_faces[key] == 1:
                faces[key] = (i, j, k)
            elif seen_faces[key] == 2:
                faces.pop(key, None)

    if not faces:
        raise GlbError("surface extérieure vide")
    ordered_keys = sorted(faces)
    used = sorted({node for key in ordered_keys for node in key})
    remap = {old: new for new, old in enumerate(used)}
    triangles = [
        (remap[faces[key][0]], remap[faces[key][1]], remap[faces[key][2]])
        for key in ordered_keys
    ]
    return used, triangles, total_volume


def _pack_vec3(values, label):
    if not values:
        raise GlbError(f"{label} vide")
    data = bytearray()
    minima = [math.inf, math.inf, math.inf]
    maxima = [-math.inf, -math.inf, -math.inf]
    for index, vector in enumerate(values):
        if len(vector) != 3:
            raise GlbError(f"{label}[{index}] sans trois composantes")
        for component in vector:
            if isinstance(component, bool) or not isinstance(
                    component, (int, float)):
                raise GlbError(f"{label}[{index}] non numérique")
            number = float(component)
            if not math.isfinite(number):
                raise GlbError(f"{label}[{index}] non fini")
        packed = struct.pack("<3f", *(float(c) for c in vector))
        unpacked = struct.unpack("<3f", packed)
        if not all(math.isfinite(value) for value in unpacked):
            raise GlbError(f"{label}[{index}] dépasse float32")
        data.extend(packed)
        for axis in range(3):
            value = unpacked[axis]
            if value < minima[axis]:
                minima[axis] = value
            if value > maxima[axis]:
                maxima[axis] = value
    return bytes(data), minima, maxima


def _pack_indices(triangles, vertex_count):
    if not triangles:
        raise GlbError("indices vides")
    data = bytearray()
    flat = []
    for index, triangle in enumerate(triangles):
        if len(triangle) != 3:
            raise GlbError(f"triangle {index} sans trois indices")
        for node in triangle:
            if isinstance(node, bool) or not isinstance(node, int):
                raise GlbError(f"triangle {index} : indice non entier")
            if node < 0 or node >= vertex_count:
                raise GlbError(f"triangle {index} : indice hors bornes")
            flat.append(node)
        data.extend(struct.pack("<3I", *triangle))
    if len(flat) % 3 != 0:
        raise GlbError("nombre d'indices non multiple de trois")
    return bytes(data), flat


class _BinBuilder:
    def __init__(self):
        self.data = bytearray()
        self.views = []

    def add(self, payload, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        offset = len(self.data)
        self.data.extend(payload)
        view = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(payload),
        }
        if target is not None:
            view["target"] = target
        self.views.append(view)
        return len(self.views) - 1

    def finish(self):
        while len(self.data) % 4:
            self.data.append(0)
        return bytes(self.data)


def _finish_glb(document, bin_data):
    document["buffers"] = [{"byteLength": len(bin_data)}]
    payload = json.dumps(
        document, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("ascii")
    while len(payload) % 4:
        payload += b" "
    padded_bin = bytes(bin_data)
    while len(padded_bin) % 4:
        padded_bin += b"\x00"
    total_length = 12 + 8 + len(payload) + 8 + len(padded_bin)
    if total_length > 0xFFFFFFFF:
        raise GlbError("GLB trop volumineux pour l'en-tête uint32")
    output = bytearray()
    output.extend(struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length))
    output.extend(struct.pack("<II", len(payload), JSON_CHUNK_TYPE))
    output.extend(payload)
    output.extend(struct.pack("<II", len(padded_bin), BIN_CHUNK_TYPE))
    output.extend(padded_bin)
    if len(output) != total_length:
        raise GlbError("longueur GLB incohérente")
    return bytes(output)


def _base_document(name, metadata, extras=None):
    asset = {
        "version": "2.0",
        "generator": "Catory ui/glb (Python stdlib)",
    }
    if metadata is not None:
        asset["extras"] = metadata
    document = {
        "asset": asset,
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{
            "name": name,
            "primitives": [{
                "attributes": {},
                "mode": 4,
            }],
        }],
    }
    if extras is not None:
        document["nodes"][0]["extras"] = extras
    return document


def _add_mesh_buffers(document, builder, positions, triangles, targets):
    position_bytes, minima, maxima = _pack_vec3(positions, "positions")
    position_view = builder.add(position_bytes, ARRAY_BUFFER)
    accessors = []
    accessors.append({
        "bufferView": position_view,
        "byteOffset": 0,
        "componentType": FLOAT,
        "count": len(positions),
        "type": "VEC3",
        "min": minima,
        "max": maxima,
    })
    target_keys = []
    for target_index, target in enumerate(targets):
        delta_bytes, delta_min, delta_max = _pack_vec3(
            target, f"cible {target_index}")
        view = builder.add(delta_bytes, ARRAY_BUFFER)
        accessors.append({
            "bufferView": view,
            "byteOffset": 0,
            "componentType": FLOAT,
            "count": len(target),
            "type": "VEC3",
            "min": delta_min,
            "max": delta_max,
        })
        target_keys.append(len(accessors) - 1)
    index_bytes, _flat = _pack_indices(triangles, len(positions))
    index_view = builder.add(index_bytes, ELEMENT_ARRAY_BUFFER)
    accessors.append({
        "bufferView": index_view,
        "byteOffset": 0,
        "componentType": UNSIGNED_INT,
        "count": len(triangles) * 3,
        "type": "SCALAR",
    })
    index_accessor = len(accessors) - 1
    primitive = document["meshes"][0]["primitives"][0]
    primitive["attributes"] = {"POSITION": 0}
    primitive["indices"] = index_accessor
    if target_keys:
        primitive["targets"] = [{"POSITION": key} for key in target_keys]
    document["accessors"] = accessors
    return target_keys, index_accessor


def encode_static_glb(name, positions, triangles, metadata, extras=None):
    """Encode un GLB statique : positions finales déformées en mètres."""
    document = _base_document(name, metadata, extras)
    builder = _BinBuilder()
    _add_mesh_buffers(document, builder, positions, triangles, ())
    document["bufferViews"] = builder.views
    return _finish_glb(document, builder.finish())


def encode_morph_glb(name, base_positions, targets, triangles, metadata,
                     times, state_weights, extras=None):
    """Encode un GLB animé par cibles de morphing réelles, pas STEP.

    `base_positions` est la référence non déformée ; chaque `targets[i]` est le
    déplacement amplifié du i-ème état réel. `state_weights[i]` liste les poids
    (un par cible) au temps `times[i]` ; l'interpolation est `STEP`, donc seuls
    les états réellement résolus sont affichés, sans interpolation physique.
    Plusieurs clés peuvent répéter les mêmes poids pour maintenir un état réel
    sur un intervalle visible, sans créer de nouveau calcul.
    """
    if not targets:
        raise GlbError("aucune cible de morphing")
    if len(times) != len(state_weights) or len(times) < len(targets):
        raise GlbError("temps, poids et cibles de tailles incohérentes")
    if len(set(times)) != len(times) or any(
            not math.isfinite(value) or value < 0.0 for value in times):
        raise GlbError("temps d'animation invalides")
    if list(times) != sorted(times):
        raise GlbError("temps d'animation non croissants")
    for index, weights in enumerate(state_weights):
        if len(weights) != len(targets):
            raise GlbError(f"poids d'état {index} de mauvaise taille")
        if not all(math.isfinite(value) for value in weights):
            raise GlbError(f"poids d'état {index} non finis")
    document = _base_document(name, metadata, extras)
    builder = _BinBuilder()
    _target_keys, index_accessor = _add_mesh_buffers(
        document, builder, base_positions, triangles, targets)
    time_bytes = struct.pack(f"<{len(times)}f", *(float(value) for value in times))
    time_view = builder.add(time_bytes, None)
    document["accessors"].append({
        "bufferView": time_view,
        "byteOffset": 0,
        "componentType": FLOAT,
        "count": len(times),
        "type": "SCALAR",
        "min": [min(struct.unpack(f"<{len(times)}f", time_bytes))],
        "max": [max(struct.unpack(f"<{len(times)}f", time_bytes))],
    })
    time_accessor = len(document["accessors"]) - 1
    output_flat = []
    for weights in state_weights:
        output_flat.extend(float(value) for value in weights)
    output_bytes = struct.pack(f"<{len(output_flat)}f", *output_flat)
    output_view = builder.add(output_bytes, None)
    document["accessors"].append({
        "bufferView": output_view,
        "byteOffset": 0,
        "componentType": FLOAT,
        "count": len(output_flat),
        "type": "SCALAR",
    })
    output_accessor = len(document["accessors"]) - 1
    document["nodes"][0]["weights"] = [
        float(value) for value in state_weights[0]]
    document["animations"] = [{
        "name": "etats-resolus-pas",
        "samplers": [{
            "input": time_accessor,
            "output": output_accessor,
            "interpolation": "STEP",
        }],
        "channels": [{
            "sampler": 0,
            "target": {"node": 0, "path": "weights"},
        }],
    }]
    document["bufferViews"] = builder.views
    return _finish_glb(document, builder.finish())


_COMPONENT_FORMATS = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}
_TYPE_COMPONENTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
}


def decode_glb(data):
    """Décode et contrôle strictement un GLB 2.0 à un tampon.

    Retourne `(document, bin_data, accesseurs)` où `accesseurs` mappe l'indice
    d'accesseur vers la liste Python des valeurs (scalaires ou tuples).
    """
    if not isinstance(data, (bytes, bytearray)):
        raise GlbError("GLB doit être binaire")
    data = bytes(data)
    if len(data) < 12:
        raise GlbError("GLB tronqué")
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION:
        raise GlbError("en-tête GLB invalide")
    if total != len(data):
        raise GlbError(f"longueur GLB {total} != {len(data)}")
    if len(data) < 20:
        raise GlbError("chunks GLB absents")
    offset = 12
    chunks = []
    while offset < len(data):
        if offset + 8 > len(data):
            raise GlbError("en-tête de chunk tronqué")
        length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + length > len(data):
            raise GlbError("chunk GLB tronqué")
        chunks.append((chunk_type, data[offset:offset + length]))
        offset += length
    if offset != len(data):
        raise GlbError("queue GLB inattendue")
    if len(chunks) != 2 or chunks[0][0] != JSON_CHUNK_TYPE or chunks[1][0] != BIN_CHUNK_TYPE:
        raise GlbError("chunks GLB attendus : JSON puis BIN")
    json_payload, bin_data = chunks[0][1], chunks[1][1]
    if len(json_payload) % 4 or len(bin_data) % 4:
        raise GlbError("chunk non aligné sur 4 octets")
    if any(byte != 0x20 for byte in json_payload[len(json_payload.rstrip(b' ')):]):
        raise GlbError("bourrage JSON non conforme")
    try:
        document = json.loads(json_payload.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GlbError(f"JSON GLB invalide : {error}") from error
    if not isinstance(document, dict):
        raise GlbError("document glTF non objet")
    asset = document.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0":
        raise GlbError("version glTF 2.0 absente")
    buffers = document.get("buffers")
    if not isinstance(buffers, list) or len(buffers) != 1:
        raise GlbError("un seul tampon attendu")
    buffer_length = buffers[0].get("byteLength")
    if not isinstance(buffer_length, int) or buffer_length <= 0:
        raise GlbError("byteLength de tampon invalide")
    if buffer_length > len(bin_data) or len(bin_data) - buffer_length > 3:
        raise GlbError("byteLength incohérent avec le chunk BIN")
    if any(byte != 0 for byte in bin_data[buffer_length:]):
        raise GlbError("bourrage BIN non nul")
    views = document.get("bufferViews")
    if not isinstance(views, list) or not views:
        raise GlbError("bufferViews absents")
    for index, view in enumerate(views):
        if not isinstance(view, dict) or view.get("buffer") != 0:
            raise GlbError(f"bufferView {index} invalide")
        view_offset = view.get("byteOffset", 0)
        view_length = view.get("byteLength")
        if (isinstance(view_offset, bool) or not isinstance(view_offset, int)
                or isinstance(view_length, bool) or not isinstance(view_length, int)):
            raise GlbError(f"bufferView {index} : bornes non entières")
        if view_offset < 0 or view_length < 0 or view_offset + view_length > buffer_length:
            raise GlbError(f"bufferView {index} hors tampon")
        if view_offset % 4:
            raise GlbError(f"bufferView {index} non aligné")
        if "byteStride" in view:
            raise GlbError(f"bufferView {index} : byteStride non géré")
    accessors = document.get("accessors")
    if not isinstance(accessors, list) or not accessors:
        raise GlbError("accesseurs absents")
    decoded = {}
    for index, accessor in enumerate(accessors):
        if not isinstance(accessor, dict):
            raise GlbError(f"accesseur {index} invalide")
        if "sparse" in accessor:
            raise GlbError(f"accesseur {index} : sparse non géré")
        if accessor.get("bufferView") != 0 and not isinstance(
                accessor.get("bufferView"), int):
            raise GlbError(f"accesseur {index} : bufferView invalide")
        view_index = accessor.get("bufferView")
        if isinstance(view_index, bool) or not isinstance(view_index, int) or not (0 <= view_index < len(views)):
            raise GlbError(f"accesseur {index} : bufferView hors bornes")
        component_type = accessor.get("componentType")
        if component_type not in _COMPONENT_FORMATS:
            raise GlbError(f"accesseur {index} : componentType invalide")
        kind = accessor.get("type")
        if kind not in _TYPE_COMPONENTS:
            raise GlbError(f"accesseur {index} : type invalide")
        count = accessor.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise GlbError(f"accesseur {index} : count invalide")
        fmt, size = _COMPONENT_FORMATS[component_type]
        components = _TYPE_COMPONENTS[kind]
        view = views[view_index]
        accessor_offset = accessor.get("byteOffset", 0)
        if isinstance(accessor_offset, bool) or not isinstance(accessor_offset, int) or accessor_offset < 0:
            raise GlbError(f"accesseur {index} : byteOffset invalide")
        stride = size * components
        if accessor_offset % size:
            raise GlbError(f"accesseur {index} non aligné sur sa composante")
        start = view.get("byteOffset", 0) + accessor_offset
        needed = count * stride
        if start + needed > view.get("byteOffset", 0) + view["byteLength"]:
            raise GlbError(f"accesseur {index} dépasse sa vue")
        if start + needed > len(bin_data):
            raise GlbError(f"accesseur {index} dépasse le tampon")
        flat = struct.unpack_from(f"<{count * components}{fmt}", bin_data, start)
        values = []
        for item in range(count):
            chunk = flat[item * components:(item + 1) * components]
            values.append(chunk[0] if components == 1 else chunk)
        if component_type == FLOAT:
            for value in values:
                items = value if components > 1 else (value,)
                if not all(math.isfinite(item) for item in items):
                    raise GlbError(f"accesseur {index} contient une valeur non finie")
        if "min" in accessor or "max" in accessor:
            if components > 1:
                columns = list(zip(*values))
            else:
                columns = [tuple(values)]
            for bound_name in ("min", "max"):
                if bound_name not in accessor:
                    continue
                bound = accessor[bound_name]
                if not isinstance(bound, list) or len(bound) != components:
                    raise GlbError(f"accesseur {index} : {bound_name} invalide")
                for axis in range(components):
                    actual = (min(columns[axis]) if bound_name == "min"
                              else max(columns[axis]))
                    if bound[axis] != actual:
                        raise GlbError(
                            f"accesseur {index} : {bound_name}[{axis}] {bound[axis]!r} != {actual!r}")
        decoded[index] = values
    return document, bin_data, decoded


def mesh_arrays(document, decoded):
    """Extrait `(positions, targets, triangles, primitive, animation)`."""
    meshes = document.get("meshes")
    if not isinstance(meshes, list) or len(meshes) != 1:
        raise GlbError("un seul maillage attendu")
    primitives = meshes[0].get("primitives")
    if not isinstance(primitives, list) or len(primitives) != 1:
        raise GlbError("une seule primitive attendue")
    primitive = primitives[0]
    if primitive.get("mode", 4) != 4:
        raise GlbError("primitive non triangulaire")
    if primitive.get("attributes", {}).get("POSITION") != 0:
        raise GlbError("attribut POSITION attendu à l'accesseur 0")
    positions = decoded[0]
    if not all(len(point) == 3 for point in positions):
        raise GlbError("positions non VEC3")
    targets = []
    for target in primitive.get("targets", []):
        accessor = target.get("POSITION") if isinstance(target, dict) else None
        if not isinstance(accessor, int) or accessor not in decoded:
            raise GlbError("cible de morphing sans POSITION")
        delta = decoded[accessor]
        if len(delta) != len(positions):
            raise GlbError("cible de morphing de taille différente")
        targets.append(delta)
    index_accessor = primitive.get("indices")
    if not isinstance(index_accessor, int) or index_accessor not in decoded:
        raise GlbError("indices absents")
    raw_indices = decoded[index_accessor]
    if len(raw_indices) % 3:
        raise GlbError("nombre d'indices non multiple de trois")
    if any(isinstance(value, bool) or not isinstance(value, int)
           for value in raw_indices):
        raise GlbError("indices non entiers")
    if any(value < 0 or value >= len(positions) for value in raw_indices):
        raise GlbError("indices hors bornes")
    triangles = [tuple(raw_indices[i:i + 3])
                 for i in range(0, len(raw_indices), 3)]
    return positions, targets, triangles, primitive, index_accessor


def verify_geometry(positions, triangles):
    """Vérifie triangle non dégénéré et volume signé extérieur positif."""
    if not triangles:
        raise GlbError("aucun triangle")
    for index, (i, j, k) in enumerate(triangles):
        normal = _cross(_sub(positions[j], positions[i]),
                        _sub(positions[k], positions[i]))
        if _norm(normal) == 0.0:
            raise GlbError(f"triangle {index} dégénéré")
    volume = signed_volume(positions, triangles)
    if not math.isfinite(volume) or volume <= 0.0:
        raise GlbError(f"volume signé non positif : {volume!r}")
    return volume


def decode_static_glb(data):
    """Décode, structure et oriente un GLB statique ; retourne un résumé."""
    document, _bin_data, decoded = decode_glb(data)
    positions, targets, triangles, _primitive, index_accessor = mesh_arrays(
        document, decoded)
    if targets:
        raise GlbError("GLB statique sans cibles attendu")
    accessor = document["accessors"][index_accessor]
    if accessor.get("componentType") != UNSIGNED_INT:
        raise GlbError("indices statiques non uint32")
    if document["accessors"][0].get("componentType") != FLOAT:
        raise GlbError("positions statiques non float32")
    volume = verify_geometry(positions, triangles)
    return {
        "document": document,
        "positions": positions,
        "triangles": triangles,
        "signed_volume_m3": volume,
    }


def decode_morph_glb(data):
    """Décode, structure, oriente et anime un GLB à cibles de morphing."""
    document, _bin_data, decoded = decode_glb(data)
    positions, targets, triangles, _primitive, index_accessor = mesh_arrays(
        document, decoded)
    if not targets:
        raise GlbError("GLB animé sans cibles de morphing")
    if document["accessors"][index_accessor].get("componentType") != UNSIGNED_INT:
        raise GlbError("indices animés non uint32")
    if document["accessors"][0].get("componentType") != FLOAT:
        raise GlbError("positions animées non float32")
    volume = verify_geometry(positions, triangles)
    animations = document.get("animations")
    if not isinstance(animations, list) or len(animations) != 1:
        raise GlbError("une animation attendue")
    animation = animations[0]
    samplers = animation.get("samplers")
    channels = animation.get("channels")
    if not isinstance(samplers, list) or len(samplers) != 1:
        raise GlbError("un sampler attendu")
    if not isinstance(channels, list) or len(channels) != 1:
        raise GlbError("un canal attendu")
    sampler = samplers[0]
    if sampler.get("interpolation") != "STEP":
        raise GlbError("interpolation STEP attendue")
    channel = channels[0]
    target = channel.get("target", {})
    if channel.get("sampler") != 0 or target.get("node") != 0 or target.get("path") != "weights":
        raise GlbError("canal d'animation weights invalide")
    times = decoded[sampler["input"]]
    weights = decoded[sampler["output"]]
    if len(weights) != len(times) * len(targets):
        raise GlbError("poids d'animation incohérents")
    node_weights = document["nodes"][0].get("weights")
    if not isinstance(node_weights, list) or len(node_weights) != len(targets):
        raise GlbError("poids par défaut absents")
    timeline = [
        {
            "time_s": times[index],
            "weights": tuple(
                weights[index * len(targets):(index + 1) * len(targets)]),
        }
        for index in range(len(times))
    ]
    return {
        "document": document,
        "positions": positions,
        "targets": targets,
        "triangles": triangles,
        "timeline": timeline,
        "signed_volume_m3": volume,
    }
