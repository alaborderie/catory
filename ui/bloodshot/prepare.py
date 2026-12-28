"""Assemble la scène GLB annotée et le plan de rendu depuis les vrais états.

Entrées (produites par ui/glb/run.py et ui/bridge/run.py, jamais recalculées) :
désignées par un manifeste suivi, data/<nom>.json, qui fixe chemins, empreintes
SHA-256 et provenance. Rien n'est choisi selon les fichiers présents.
Sorties : scene.glb (géométrie et couleurs COLOR_0), plan.txt (textes du film),
manifest.json (empreintes et valeurs affichées). Aucune physique ici.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ui.glb.glb import decode_glb, decode_morph_glb, decode_static_glb  # noqa: E402

# Caméra unique, écrite dans le plan : cible, direction cible vers œil, distance, champ vertical.
TARGET, BACK, DISTANCE, FOV_DEG = (0.485, 0.025, -0.04), (-0.2, 0.34, 1.0), 3.4, 12.4
SOLID_LEGEND, PLATE_LEGEND = (0.5, -0.09, 0.0), (0.5, -0.08, 0.0)
DATA = Path(__file__).resolve().parent / "data"
STATES = (("025", 25), ("050", 50), ("100", 100))
# viridis (matplotlib, domaine public CC0), arrêts en sRGB 8 bits.
VIRIDIS = ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))
EDGE, AXIS = (0.02, 0.02, 0.02), ((0.6, 0.02, 0.02), (0.02, 0.35, 0.02), (0.02, 0.05, 0.6))


class InputError(ValueError):
    pass


def linear(channel):
    c = channel / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def colour(value, top):
    """Couleur linéaire viridis de value dans [0, top]."""
    if not (top > 0 and -1e-9 <= value <= top * (1 + 1e-6)):
        raise InputError(f"valeur hors échelle : {value} / {top}")
    s = min(max(value / top, 0.0), 1.0) * (len(VIRIDIS) - 1)
    i = min(int(s), len(VIRIDIS) - 2)
    f = s - i
    return tuple(linear(VIRIDIS[i][k] * (1 - f) + VIRIDIS[i + 1][k] * f) for k in range(3))


def parse_at2(text):
    """Format CATORY 1 de ui/bridge : (nœuds, cellules, frames)."""
    try:
        lines = iter(text.split("\n"))
        if next(lines) != "CATORY 1":
            raise InputError("en-tête CATORY 1 attendu")

        def count(tag):
            name, n = next(lines).split(" ")
            if name != tag or not 0 < int(n) <= 50000:
                raise InputError(f"section {tag} invalide")
            return int(n)

        def numbers(n):
            values = [float(v) for v in next(lines).split(" ")]
            if len(values) != n or not all(map(math.isfinite, values)):
                raise InputError("ligne numérique invalide")
            return values

        nodes = [numbers(2) for _ in range(count("NODES"))]
        cells = []
        for _ in range(count("CELLS")):
            cell = [int(v) for v in next(lines).split(" ")]
            if len(cell) != 3 or not all(0 <= i < len(nodes) for i in cell):
                raise InputError("cellule invalide")
            cells.append(cell)
        frames = []
        for _ in range(count("FRAMES")):
            tag, load, force = next(lines).split(" ")
            if tag != "FRAME" or not (math.isfinite(float(load)) and math.isfinite(float(force))):
                raise InputError("frame invalide")
            values = [numbers(3) for _ in nodes]
            if not all(0.0 <= d <= 1.0 for _, _, d in values):
                raise InputError("damage hors [0, 1]")
            frames.append((float(load), float(force), values))
        if next(lines) != "END":
            raise InputError("fin END attendue")
        return nodes, cells, frames
    except (StopIteration, ValueError) as error:
        raise InputError(f"at2 illisible : {error}") from error


class Mesh:
    def __init__(self):
        self.p, self.c, self.i = [], [], []

    def add(self, points, colours, triangles):
        base = len(self.p)
        self.p += points
        self.c += colours
        self.i += [base + v for t in triangles for v in t]

    def bar(self, a, b, radius, rgb):
        """Prisme à base carrée de a vers b, pour arêtes, axes et échelle."""
        d = [b[k] - a[k] for k in range(3)]
        n = math.sqrt(sum(v * v for v in d))
        d = [v / n for v in d]
        h = (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0)

        def cross(u, v):
            return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]

        s = cross(d, h)
        s = [v * radius / math.sqrt(sum(x * x for x in s)) for v in s]
        t = cross(d, s)
        ring = lambda o: [tuple(o[k] + x * s[k] + y * t[k] for k in range(3))
                          for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        for k in range(4):
            j = (k + 1) % 4
            faces += [(k, j, 4 + j), (k, 4 + j, 4 + k)]
        self.add(ring(a) + ring(b), [rgb] * 8, faces)


def box_edges(mesh, lo, hi, radius, rgb):
    corners = [tuple((hi if m >> k & 1 else lo)[k] for k in range(3)) for m in range(8)]
    for m in range(8):
        for k in range(3):
            if not m >> k & 1:
                mesh.bar(corners[m], corners[m | 1 << k], radius, rgb)


def screen_axes():
    """Vecteurs unitaires droite et haut de l'écran pour la caméra fixe."""
    n = math.sqrt(sum(v * v for v in BACK))
    f = [-v / n for v in BACK]
    r = math.hypot(f[0], f[2])
    right = (-f[2] / r, 0.0, f[0] / r)
    up = (right[1] * f[2] - right[2] * f[1], right[2] * f[0] - right[0] * f[2], right[0] * f[1] - right[1] * f[0])
    return right, up


def offset(point, dx, dy):
    """point déplacé de dx vers la droite et dy vers le haut de l'écran (mètres)."""
    right, up = screen_axes()
    return tuple(point[k] + dx * right[k] + dy * up[k] for k in range(3))


def anchor(point, dx, dy, text):
    return "A " + " ".join(f"{v:.5f}" for v in point) + f" {dx} {dy} 13 {text}"


def legend(mesh, center, steps=64):
    """Échelle de couleurs face à la caméra, rendue avec les surfaces (0,5 × 0,022 m)."""
    for s in range(steps + 1):
        x = 0.5 * s / steps - 0.25
        rgb = colour(s / steps, 1.0)
        mesh.add([offset(center, x, -0.011), offset(center, x, 0.011)], [rgb, rgb], [])
    base = len(mesh.p) - 2 * (steps + 1)
    for s in range(steps):
        a = base + 2 * s
        mesh.i += [a, a + 2, a + 3, a, a + 3, a + 1]


def write_glb(meshes, extras):
    """meshes : {nom: Mesh}. Un nœud par maillage, POSITION/NORMAL/COLOR_0."""
    blob, views, accessors, out_meshes, nodes = bytearray(), [], [], [], []

    def accessor(fmt, rows, ctype, kind, target, bounds=False):
        offset = len(blob)
        for row in rows:
            blob.extend(struct.pack("<" + fmt, *row))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob) - offset,
                      "target": target})
        item = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(rows), "type": kind}
        if bounds:
            stored = [struct.unpack("<3f", struct.pack("<3f", *r)) for r in rows]
            item["min"] = [min(r[k] for r in stored) for k in range(3)]
            item["max"] = [max(r[k] for r in stored) for k in range(3)]
        accessors.append(item)
        return len(accessors) - 1

    for name, mesh in meshes.items():
        # Sommets dupliqués par triangle : normales plates, couleurs inchangées.
        p, n, c = [], [], []
        for t in range(0, len(mesh.i), 3):
            a, b, d = (mesh.p[v] for v in mesh.i[t:t + 3])
            u, w = [b[k] - a[k] for k in range(3)], [d[k] - a[k] for k in range(3)]
            normal = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
            length = math.sqrt(sum(v * v for v in normal))
            if length == 0:
                raise InputError(f"triangle dégénéré dans {name}")
            for v in mesh.i[t:t + 3]:
                p.append(mesh.p[v])
                n.append(tuple(x / length for x in normal))
                c.append(mesh.c[v])
        attributes = {
            "POSITION": accessor("3f", p, 5126, "VEC3", 34962, bounds=True),
            "NORMAL": accessor("3f", n, 5126, "VEC3", 34962),
            "COLOR_0": accessor("3f", c, 5126, "VEC3", 34962),
        }
        indices = accessor("I", [(k,) for k in range(len(p))], 5125, "SCALAR", 34963)
        out_meshes.append({"primitives": [{"attributes": attributes, "indices": indices,
                                           "material": 0, "mode": 4}]})
        nodes.append({"name": name, "mesh": len(out_meshes) - 1})
    document = {
        "asset": {"version": "2.0", "generator": "catory ui/bloodshot", "extras": extras},
        "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes,
        "meshes": out_meshes, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
        "materials": [{"doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 1}}],
    }
    head = json.dumps(document, ensure_ascii=True, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    blob += b"\0" * (-len(blob) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob))
            + struct.pack("<I4s", len(head), b"JSON") + head
            + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


def fr(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def load_spec(name):
    spec = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    if spec["name"] != name:
        raise InputError(f"manifeste {name} : nom incohérent")
    return spec


def attested(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise InputError(f"{path.name} : empreinte différente du manifeste")
    return data


def context(material):
    def g(value):
        return f"{value:g}".replace(".", ",").replace("e-0", "e-")

    return (f"E = {g(material['young_pa'])} Pa, nu = {g(material['poisson'])}, "
            f"épaisseur {g(material['thickness_m'] * 1000)} mm, Gc = {g(material['gc_j_m2'])} J/m², "
            f"longueur interne {g(material['length_m'] * 1000)} mm, eta = {g(material['eta'])}")


def build(spec, root=ROOT):
    solid_spec, at2_spec = spec["solid"], spec["at2"]
    glb_dir = root / solid_spec["dir"]
    proof = json.loads((glb_dir / "proof.json").read_text())
    hashes = {f["file"]: f["sha256"] for f in proof["files"]}
    amplification = proof["amplification"]["factor"]
    if amplification != solid_spec["amplification"]:
        raise InputError("amplification différente du manifeste")
    sources = {}

    def read(name):
        digest = solid_spec["sha256"][name]
        if hashes.get(name) != digest:
            raise InputError(f"{name} : proof.json et manifeste divergent")
        data = attested(glb_dir / name, digest)
        sources[name] = digest
        return data

    reference = decode_morph_glb(read("solid-tension-animation.glb"))["positions"]
    states = []
    for tag, mpa in STATES:
        solid = decode_static_glb(read(f"solid-tension-state-{tag}.glb"))
        if len(solid["positions"]) != len(reference):
            raise InputError("maillages incompatibles")
        # Déplacement réel (mm) : (déformé - référence) / amplification, repère glTF.
        moves = [math.dist(p, r) / amplification * 1000.0 for p, r in zip(solid["positions"], reference)]
        states.append((tag, mpa, solid, moves))
    top_mm = max(max(s[3]) for s in states)
    at2_bytes = attested(root / at2_spec["path"], at2_spec["sha256"])
    sources["at2.txt"] = at2_spec["sha256"]
    nodes, cells, frames = parse_at2(at2_bytes.decode("ascii"))

    lo = tuple(min(p[k] for p in reference) for k in range(3))
    hi = tuple(max(p[k] for p in reference) for k in range(3))
    meshes = {}

    frame3d = Mesh()
    box_edges(frame3d, lo, hi, 0.0009, EDGE)
    origin = (-0.085, -0.02, 0.0)
    for k, end in enumerate(((0.06, 0, 0), (0, 0, -0.06), (0, 0.06, 0))):  # x, y, z Catory
        frame3d.bar(origin, tuple(origin[j] + end[j] for j in range(3)), 0.0022, AXIS[k])
    frame3d.bar((0.9, 0.165, 0.0), (1.0, 0.165, 0.0), 0.0022, EDGE)
    legend(frame3d, SOLID_LEGEND)
    meshes["solid:frame"] = frame3d
    for tag, _, solid, moves in states:
        mesh = Mesh()
        mesh.add(solid["positions"], [colour(v, top_mm) for v in moves], solid["triangles"])
        meshes[f"solid:{tag}"] = mesh

    plate = Mesh()
    width, height = max(x for x, _ in nodes) / 1000, max(y for _, y in nodes) / 1000
    corners = [(0, 0), (width, 0), (width, height), (0, height)]
    for i, a in enumerate(corners):
        b = corners[(i + 1) % 4]
        plate.bar((*a, 0.004), (*b, 0.004), 0.0009, EDGE)
    for k, end in enumerate(((0.16, 0, 0), (0, 0.235, 0))):  # x, y du solveur, origine (0 ; 0)
        o = (0.0, 0.0, 0.008)
        plate.bar(o, tuple(o[j] + end[j] for j in range(3)), 0.0035, AXIS[k])
    plate.bar((0.9, 0.235, 0.0), (1.0, 0.235, 0.0), 0.0022, EDGE)
    legend(plate, PLATE_LEGEND)
    meshes["at2:frame"] = plate
    for n, (_, _, values) in enumerate(frames):
        mesh = Mesh()
        points = [((x + amplification * ux / 1000) / 1000, (y + amplification * uy / 1000) / 1000, 0.0)
                  for (x, y), (ux, uy, _) in zip(nodes, values)]
        mesh.add(points, [colour(d, 1.0) for _, _, d in values], cells)
        meshes[f"at2:{n}"] = mesh

    # Plan : STEP, nœuds visibles (N), textes écran (T x y taille) et ancrés (A X Y Z dx dy taille).
    steps, shown = [], []
    total = len(states) + len(frames)

    def common(title, subtitle, index, label, digest):
        return [f"T 36 468 12 Provenance [{spec['name']}] : {label}. SHA-256 {digest[:12]}.",
                f"T 36 26 22 {title}", f"T 36 56 13 {subtitle}",
                f"T 850 26 13 état {index}/{total}",
                f"T 36 488 12 Caméra fixe. Contour noir : géométrie initiale. Déplacements amplifiés ×{amplification:g}.",
                "T 36 508 12 Seuls les états calculés sont montrés : aucune interpolation."]

    for i, (tag, mpa, _, moves) in enumerate(states):
        steps.append(["N solid:frame", f"N solid:{tag}"] + common(
            f"Barre d'acier 3D en traction : {mpa} MPa",
            "solveur Blood solid, 240 tétraèdres T4, E = 210 GPa, nu = 0,3, 1 × 0,1 × 0,1 m", i + 1,
            solid_spec["label"], sources[f"solid-tension-state-{tag}.glb"]) + [
            f"T 36 82 15 |u| max réel : {fr(max(moves), 4)} mm",
            anchor(offset(SOLID_LEGEND, 0, 0.011), -50, -22, "|u| réel (mm)"),
            anchor(offset(SOLID_LEGEND, -0.25, 0), -18, -8, "0"),
            anchor(offset(SOLID_LEGEND, 0.25, 0), 10, -8, fr(top_mm, 4)),
            "A -0.025 -0.02 0 4 -8 13 x", "A -0.085 -0.02 -0.06 8 -14 13 y", "A -0.085 0.04 0 -4 -20 13 z",
            "A 0.95 0.165 0 -18 -24 13 0,1 m",
        ])
        shown.append({"state": f"solid-{tag}", "stress_mpa": mpa, "u_max_mm": max(moves)})
    for n, (load, force, values) in enumerate(frames):
        damage = [d for _, _, d in values]
        steps.append(["N at2:frame", f"N at2:{n}"] + common(
            f"Plaque AT2 : déplacement imposé {fr(load, 0)} µm",
            "solveur Blood plane (AT2), contraintes planes, 8 triangles, 1000 × 200 mm",
            len(states) + n + 1, at2_spec["label"], sources["at2.txt"]) + [
            f"T 36 82 15 force : {fr(force * 1000, 3)} mN    endommagement d : "
            f"{fr(min(damage), 4)} à {fr(max(damage), 4)}",
            f"T 36 106 13 {context(at2_spec['material'])}",
            anchor(offset(PLATE_LEGEND, 0, 0.011), -90, -22, "endommagement d (sans unité)"),
            anchor(offset(PLATE_LEGEND, -0.25, 0), -18, -8, "0"),
            anchor(offset(PLATE_LEGEND, 0.25, 0), 10, -8, "1"),
            "A 0.16 0 0.008 -4 6 14 x", "A 0 0.235 0.008 -16 -10 14 y", "A 0 0 0.008 -62 -4 13 O (0 ; 0)",
            "A 0.95 0.235 0 -18 -24 13 0,1 m",
        ])
        shown.append({"state": f"at2-{n}", "displacement_um": load, "force_n": force,
                      "damage_min": min(damage), "damage_max": max(damage)})
    camera = "C " + " ".join(str(v) for v in (*TARGET, *BACK, DISTANCE, FOV_DEG)) + "\n"
    plan = camera + "".join("STEP\n" + "\n".join(s) + "\n" for s in steps)
    extras = {"amplification": amplification, "units": "m", "axes": proof["axes"],
              "colour": {"map": "viridis", "solid": ["|u| mm", 0, top_mm], "at2": ["d", 0, 1]},
              "sources_sha256": sources, "dataset": spec["name"],
              "provenance": {"solid": solid_spec["label"], "at2": at2_spec["label"]},
              "note": "Les 7 états sont des nœuds d'une même scène : afficher un seul solid:* ou at2:* à la fois."}
    scene = write_glb(meshes, extras)
    # Relecture par le décodeur indépendant de ui/glb.
    decode_glb(scene)
    manifest = {"sources_sha256": sources, "scene_sha256": hashlib.sha256(scene).hexdigest(),
                "scene_bytes": len(scene), "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
                "amplification": amplification, "solid_colour_max_mm": top_mm,
                "steps": shown, "meshes": list(meshes), "dataset": spec["name"],
                "provenance": {"solid": solid_spec["label"], "at2": at2_spec["label"],
                               "attestation": spec["attestation"]}}
    return scene, plan, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="nom d'un manifeste data/<nom>.json")
    parser.add_argument("--output", type=Path, help="défaut : ui/bloodshot/out/<nom>")
    args = parser.parse_args(argv)
    try:
        scene, plan, manifest = build(load_spec(args.dataset))
    except (OSError, ValueError, KeyError) as error:
        print(f"préparation impossible : {error}", file=sys.stderr)
        return 1
    args.output = args.output or Path(__file__).resolve().parent / "out" / args.dataset
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scene.glb").write_bytes(scene)
    (args.output / "plan.txt").write_text(plan, encoding="utf-8")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"ok : {len(manifest['steps'])} états, scene.glb {len(scene)} octets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
