#!/usr/bin/env python3
"""Exemple analytique reproductible de l'éditeur : bande en traction.

Maillage Gmsh 2.2 ASCII en millimètres, import strict -> modèle SI versionné
-> entrée texte réelle de `plane`. Aucun solveur n'est lancé.

Bande 1000 x 200 mm, épaisseur 10 mm, E = 210 GPa, nu = 0,3, maillage T3 à
2 triangles. Bord gauche bloqué en x, coin inférieur gauche bloqué en y,
42 kN répartis sur les deux nœuds du bord droit (21 kN chacun, effort nodal
cohérent d'une traction uniforme sur une arête droite).

Solution analytique plane (exacte aux nœuds pour ce T3) :
  sigma_xx = F / (H t) = 21 MPa
  ux(x)    = sigma_xx x / E  ->  ux(1 m) = 1e-4 m
  uy(y)    = -nu sigma_xx y / E  ->  uy(0,2 m) = -6e-6 m

Usage depuis la racine du dépôt :

    python3 ui/editor/examples/traction_strip.py DOSSIER_SORTIE
"""

import hashlib
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import EditorModel, import_gmsh  # noqa: E402

MSH_PATH = Path(__file__).resolve().with_name("traction_strip.msh")
E_PA = 210e9
NU = 0.3
THICKNESS_M = 0.01
TOTAL_FORCE_N = 42000.0


def build_model():
    model = import_gmsh(
        MSH_PATH, unit="mm", E_Pa=E_PA, nu=NU,
        thickness_m=THICKNESS_M)
    model.fix_group("left", "x", 0.0)
    model.fix_group("bottom_left", "y", 0.0)
    right = model.nodes_in_group("right")
    if len(right) != 2:
        raise RuntimeError(
            f"deux nœuds à droite attendus, {len(right)} trouvés")
    share = TOTAL_FORCE_N / len(right)
    for node_id in right:
        model.force(node_id, "x", share)
    model.validate()
    return model


def analytic_values(model):
    xs = [node.x_m for node in model.nodes]
    ys = [node.y_m for node in model.nodes]
    length = max(xs) - min(xs)
    height = max(ys) - min(ys)
    area = height * model.thickness_m
    sigma = TOTAL_FORCE_N / area
    ux_tip = sigma * length / model.material.E_Pa
    uy_top = -model.material.nu * sigma * height / model.material.E_Pa
    return {
        "L_m": length,
        "H_m": height,
        "A_m2": area,
        "sigma_xx_Pa": sigma,
        "u_x_L_m": ux_tip,
        "u_y_top_m": uy_top,
    }


def check_model(model):
    right_nodes = model.nodes_in_group("right")
    if len(right_nodes) != 2:
        raise RuntimeError(
            f"deux nœuds à droite attendus, {len(right_nodes)} trouvés")
    right_total = math.fsum(
        item.value_N for item in model.forces
        if item.node in right_nodes and item.axis == "x")
    if not math.isclose(right_total, TOTAL_FORCE_N, rel_tol=1e-15,
                        abs_tol=0.0):
        raise RuntimeError(
            f"charge totale à droite {right_total} != {TOTAL_FORCE_N}")
    if len(model.forces) != len(right_nodes):
        raise RuntimeError("charges nodales hors bord droit ou en double")
    share = TOTAL_FORCE_N / len(right_nodes)
    for node_id in right_nodes:
        node_forces = [item for item in model.forces
                       if item.node == node_id]
        if (len(node_forces) != 1 or node_forces[0].axis != "x"
                or not math.isclose(node_forces[0].value_N, share,
                                    rel_tol=1e-15, abs_tol=0.0)):
            raise RuntimeError(
                f"charge nodale incorrecte au nœud droit {node_id}")
    ys = [node.y_m for node in model.nodes]
    moment = math.fsum(
        -model.nodes[item.node - 1].y_m * item.value_N
        for item in model.forces if item.axis == "x")
    expected_moment = -TOTAL_FORCE_N * (max(ys) + min(ys)) / 2.0
    if not math.isclose(moment, expected_moment, rel_tol=1e-14,
                        abs_tol=1e-12):
        raise RuntimeError(
            f"moment des charges {moment} != {expected_moment}")
    left_nodes = set(model.nodes_in_group("left"))
    fixes = {(item.node, item.axis, item.value_m)
             for item in model.constraints}
    for node_id in left_nodes:
        if (node_id, "x", 0.0) not in fixes:
            raise RuntimeError(f"bord gauche non bloqué en x : nœud {node_id}")
    corner = model.nodes_in_group("bottom_left")
    if len(corner) != 1 or (corner[0], "y", 0.0) not in fixes:
        raise RuntimeError("coin inférieur gauche non bloqué en y")
    values = analytic_values(model)
    expected = {
        "L_m": 1.0,
        "H_m": 0.2,
        "A_m2": 0.002,
        "sigma_xx_Pa": 21e6,
        "u_x_L_m": 1e-4,
        "u_y_top_m": -6e-6,
    }
    for key, target in expected.items():
        if not math.isclose(values[key], target, rel_tol=1e-14,
                            abs_tol=1e-18):
            raise RuntimeError(
                f"valeur analytique {key}={values[key]!r} != {target!r}")
    return values


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print(
            "erreur : usage attendu : python3 "
            "ui/editor/examples/traction_strip.py DOSSIER_SORTIE",
            file=sys.stderr)
        return 2
    output_dir = Path(args[0])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        model = build_model()
        values = check_model(model)
        model_path = output_dir / "model.json"
        plane_path = output_dir / "model.plane.txt"
        model.save(model_path)
        model.write_plane(plane_path)
        reloaded = EditorModel.load(model_path)
        if reloaded.to_dict() != model.to_dict():
            raise RuntimeError("aller-retour JSON non identique")
        plane_text = reloaded.to_plane_text()
        if plane_text != model.to_plane_text():
            raise RuntimeError("entrée plane non identique après relecture")
        if plane_path.read_text(encoding="ascii") != plane_text:
            raise RuntimeError("fichier plane écrit incohérent")
        report = {
            "E_Pa": E_PA,
            "nu": NU,
            "thickness_m": THICKNESS_M,
            "force_N": TOTAL_FORCE_N,
            "nodes": len(model.nodes),
            "triangles": len(model.triangles),
            **values,
            "model_sha256": hashlib.sha256(
                model_path.read_bytes()).hexdigest(),
            "plane_sha256": hashlib.sha256(
                plane_path.read_bytes()).hexdigest(),
        }
    except (OSError, RuntimeError) as error:
        print(f"erreur : {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001
        print(
            f"erreur : échec inattendu ({type(error).__name__}) : {error}",
            file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
