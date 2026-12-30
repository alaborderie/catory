#!/usr/bin/env python3
"""Exemple Gmsh 2D multi-éléments : poutre console encastrée.

Maillage Gmsh 2.2 ASCII en millimètres d'une poutre 1000 x 200 mm, épaisseur
10 mm, grille régulière 8 x 2 (27 nœuds, 32 triangles T3). Groupes physiques :
`clamp` (2 segments à x = 0), `tip_load` (2 segments à x = 1000 mm) et `beam`
(32 triangles).

Le script importe le maillage en mm, encastre le groupe `clamp` (ux = uy = 0),
applique 10 000 N vers le bas sur `tip_load` par la charge consistante T3
`edge_traction` (répartition exacte -2500, -5000, -2500 N), vérifie l'équilibre
global et l'aller-retour JSON, puis produit les variantes A (acier, E = 210
GPa) et B (aluminium, E = 70 GPa) avec les sorties `model-a.json`,
`model-a.plane.txt`, `model-b.json`, `model-b.plane.txt`. La référence
analytique Euler-Bernoulli est delta_eb = F L^3 / (3 E I), I = t H^3 / 12
(ordre de grandeur indicatif : deux couches de T3 linéaires sont nettement
plus raides en flexion, donc `delta_eb` ne sert pas de critère d'acceptation
sur ce maillage grossier). Aucun solveur n'est lancé.

Usage depuis la racine du dépôt :

    python3 ui/editor/examples/cantilever_2d.py DOSSIER_SORTIE
"""

import hashlib
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import EditorError, EditorModel, import_gmsh  # noqa: E402

MSH_PATH = Path(__file__).resolve().with_name("cantilever_2d.msh")
NU = 0.3
THICKNESS_M = 0.01
TOTAL_FORCE_N = -10000.0
LENGTH_M = 1.0
HEIGHT_M = 0.2

VARIANTS = (
    ("a", "acier", 210e9),
    ("b", "aluminium", 70e9),
)


def build_model(E_Pa):
    model = import_gmsh(
        MSH_PATH, unit="mm", E_Pa=E_Pa, nu=NU,
        thickness_m=THICKNESS_M)
    model.fix_group("clamp", "x", 0.0)
    model.fix_group("clamp", "y", 0.0)
    model.force_group(
        "tip_load", "y", TOTAL_FORCE_N, mode="edge_traction")
    model.validate_ready_for_solve()
    return model


def analytic_values(model):
    inertia = model.thickness_m * HEIGHT_M ** 3 / 12.0
    delta = abs(TOTAL_FORCE_N) * LENGTH_M ** 3 / (
        3.0 * model.material.E_Pa * inertia)
    return {
        "E_Pa": model.material.E_Pa,
        "I_m4": inertia,
        "delta_eb_m": delta,
    }


def check_model(model):
    xs = [node.x_m for node in model.nodes]
    ys = [node.y_m for node in model.nodes]
    length = max(xs) - min(xs)
    height = max(ys) - min(ys)
    if not math.isclose(length, LENGTH_M, rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError(f"longueur de poutre {length!r} != {LENGTH_M!r}")
    if not math.isclose(height, HEIGHT_M, rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError(f"hauteur de poutre {height!r} != {HEIGHT_M!r}")

    clamp_nodes = model.nodes_in_group("clamp")
    if clamp_nodes != [1, 2, 3]:
        raise RuntimeError(f"nœuds clamp inattendus : {clamp_nodes}")
    expected_fixes = {
        (node_id, axis, 0.0)
        for node_id in clamp_nodes for axis in ("x", "y")
    }
    observed_fixes = {
        (item.node, item.axis, item.value_m) for item in model.constraints
    }
    if len(model.constraints) != 6 or observed_fixes != expected_fixes:
        raise RuntimeError("appuis clamp incorrects")

    tip_nodes = model.nodes_in_group("tip_load")
    if tip_nodes != [25, 26, 27]:
        raise RuntimeError(f"nœuds tip_load inattendus : {tip_nodes}")
    expected_forces = [
        (25, "y", -2500.0), (26, "y", -5000.0), (27, "y", -2500.0)]
    observed_forces = [
        (item.node, item.axis, item.value_N) for item in model.forces]
    if observed_forces != expected_forces:
        raise RuntimeError(
            f"répartition des charges incorrecte : {observed_forces}")

    total_fx = math.fsum(
        item.value_N for item in model.forces if item.axis == "x")
    total_fy = math.fsum(
        item.value_N for item in model.forces if item.axis == "y")
    moment = math.fsum(
        model.nodes[item.node - 1].x_m * item.value_N
        for item in model.forces if item.axis == "y") - math.fsum(
        model.nodes[item.node - 1].y_m * item.value_N
        for item in model.forces if item.axis == "x")
    if not math.isclose(total_fx, 0.0, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f"résultante Fx non nulle : {total_fx!r}")
    if not math.isclose(
            total_fy, TOTAL_FORCE_N, rel_tol=1e-15, abs_tol=1e-12):
        raise RuntimeError(
            f"résultante Fy {total_fy!r} != {TOTAL_FORCE_N!r}")
    expected_moment = TOTAL_FORCE_N * LENGTH_M
    if not math.isclose(
            moment, expected_moment, rel_tol=1e-15, abs_tol=1e-12):
        raise RuntimeError(
            f"moment global {moment!r} != {expected_moment!r}")

    values = analytic_values(model)
    if not math.isclose(
            values["I_m4"],
            THICKNESS_M * HEIGHT_M ** 3 / 12.0,
            rel_tol=1e-15, abs_tol=0.0):
        raise RuntimeError("inertie analytique incohérente")
    return values


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print(
            "erreur : usage attendu : python3 "
            "ui/editor/examples/cantilever_2d.py DOSSIER_SORTIE",
            file=sys.stderr)
        return 2
    output_dir = Path(args[0])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "nodes": 27,
            "triangles": 32,
            "L_m": LENGTH_M,
            "H_m": HEIGHT_M,
            "thickness_m": THICKNESS_M,
            "force_N": TOTAL_FORCE_N,
            "I_m4": THICKNESS_M * HEIGHT_M ** 3 / 12.0,
            "variants": {},
        }
        for key, material_name, E_Pa in VARIANTS:
            model = build_model(E_Pa)
            values = check_model(model)
            if not math.isclose(
                    values["delta_eb_m"],
                    abs(TOTAL_FORCE_N) * LENGTH_M ** 3 / (
                        3.0 * E_Pa * values["I_m4"]),
                    rel_tol=1e-15, abs_tol=0.0):
                raise RuntimeError("flèche analytique incohérente")
            model_path = output_dir / f"model-{key}.json"
            plane_path = output_dir / f"model-{key}.plane.txt"
            model.save(model_path)
            model.write_plane(plane_path)
            reloaded = EditorModel.load(model_path)
            reloaded.validate_ready_for_solve()
            if reloaded.to_dict() != model.to_dict():
                raise RuntimeError("aller-retour JSON non identique")
            if reloaded.to_json() != model.to_json():
                raise RuntimeError("sérialisation JSON non identique")
            check_model(reloaded)
            plane_text = reloaded.to_plane_text()
            if plane_text != model.to_plane_text():
                raise RuntimeError("entrée plane non identique après relecture")
            if plane_path.read_text(encoding="ascii") != plane_text:
                raise RuntimeError("fichier plane écrit incohérent")
            report["variants"][key] = {
                "material": material_name,
                "E_Pa": E_Pa,
                "nu": NU,
                "delta_eb_m": values["delta_eb_m"],
                "model_sha256": hashlib.sha256(
                    model_path.read_bytes()).hexdigest(),
                "plane_sha256": hashlib.sha256(
                    plane_path.read_bytes()).hexdigest(),
            }
    except (EditorError, OSError, RuntimeError) as error:
        print(f"erreur : {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001
        print(
            f"erreur : échec inattendu ({type(error).__name__}) : {error}",
            file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


# Référence discrète T3 exacte en rationnels (fractions) pour le maillage figé
# `cantilever_2d.msh` (SHA-256 ci-dessous) : contrôle d'exactitude discrète du
# modèle éléments finis T3 indépendant du solveur Catory, et NON une validation
# expérimentale ni analytique continue.
DISCRETE_T3_REF_MSH_SHA256 = (
    "8391fe2bfd97d02bc6ba90112467082e0018ad09375b46d9bb869d820cfef992"
)
DISCRETE_T3_REF_TIP_NODE_IDS = (25, 26, 27)
DISCRETE_T3_REF_TIP_FORCES_Y_N = (-2500.0, -5000.0, -2500.0)
DISCRETE_T3_REF_TIP_UY_STEEL_M = (
    -1.2287701820696313e-3,
    -1.227654237244854e-3,
    -1.2272471515543728e-3,
)
DISCRETE_T3_REF_TIP_UY_ALUMINUM_M = tuple(
    3.0 * v for v in DISCRETE_T3_REF_TIP_UY_STEEL_M
)
DISCRETE_T3_REF_ENERGY_STEEL_J = 6.13915726014214
DISCRETE_T3_REF_ENERGY_ALUMINUM_J = 18.41747178042642
DISCRETE_T3_REF_PEAK_VM_PA = 76421967.16357774
DISCRETE_T3_REF_CLAMP_MOMENT_NM = 10000.0

# Tolérances motivées :
# - Déplacements (48 DDL libres) et énergie : `1e-9` en relatif, soit ~2,0
#   décades au-dessus de l'écart max observé sur les 48 DDL (~1,03e-11 sur les
#   petits ux de fibre moyenne ; ~2,77e-14 sur les flèches uy en bout et ~1,91e-14
#   sur l'énergie) et ~1,8 décade au-dessus du résidu PCG (~1,6e-11), tout en
#   rejetant immédiatement toute erreur commune d'échelle, d'unité, d'épaisseur,
#   de module ou d'assemblage.
# - Contraintes des 32 cellules (sx, sy, tau_xy, von Mises) : `1e-8` relatif au
#   pic de contrainte (~76,42 MPa, soit ~0,76 Pa, ~4,5 décades au-dessus de
#   l'écart max observé 2,57e-5 Pa sur 1026Z).
# - Équilibre global (forces et moment à l'encastrement) et 54 composantes de
#   réactions nodales (appuis et DDL libres) : `1e-6` en absolu (N et N·m) face
#   à 10 000 N et 10 000 N·m (bilans globaux ~5e-12 ; réactions nodales libres
#   <= 3,2e-8 N vs référence rationnelle ; cohérence interne forces intégrées
#   des contraintes <= 7,28e-12 N).
# - Convergence SOLVE : résidu PCG <= `1e-9` (volontairement plus strict que
#   l'acceptation 1e-8 du solveur après redémarrages ; observé ~1,6e-11) et
#   itérations strictement positives (`iters >= 1`) sur ce cas chargé.
DISCRETE_T3_REL_TOL = 1e-9
DISCRETE_T3_STRESS_REL_TOL = 1e-8
DISCRETE_T3_EQUILIBRIUM_ABS_TOL = 1e-6
DISCRETE_T3_SOLVE_RESIDUAL_TOL = 1e-9


def _solve_discrete_t3_rational(mesh_path, E_MPa):
    """Résout exactement en rationnels (Fraction) le modèle T3 `cantilever_2d`.

    Indépendant du code solveur Catory : nœuds en mm, forces en N, E en MPa,
    nu = 3/10, épaisseur = 10 mm. Renvoie u (m), R (N), contraintes des 32
    cellules en Pa (sx, sy, tau_xy, vm) et l'énergie intégrée (J).
    """
    from fractions import Fraction as Q

    raw = Path(mesh_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DISCRETE_T3_REF_MSH_SHA256:
        raise EditorError(
            f"empreinte de maillage inattendue : {digest} "
            f"(attendu {DISCRETE_T3_REF_MSH_SHA256})")
    lines = raw.decode("ascii").splitlines()
    n_start = lines.index("$Nodes") + 2
    nodes_mm = [
        tuple(map(Q, line.split()[1:3]))
        for line in lines[n_start:n_start + 27]
    ]
    e_start = lines.index("$Elements") + 2
    cells = [
        tuple(int(v) - 1 for v in line.split()[-3:])
        for line in lines[e_start:e_start + 36]
        if line.split()[1] == "2"
    ]
    if len(nodes_mm) != 27 or len(cells) != 32:
        raise EditorError("maillage discret T3 non conforme (27 nœuds, 32 T3)")

    n_dof = 54
    K = [[Q(0)] * n_dof for _ in range(n_dof)]
    nu = Q(3, 10)
    E_q = Q(E_MPa)
    for tri in cells:
        xs, ys = zip(*(nodes_mm[i] for i in tri))
        b = [ys[i - 2] - ys[i - 1] for i in range(3)]
        c = [xs[i - 1] - xs[i - 2] for i in range(3)]
        area2 = sum(x * bv for x, bv in zip(xs, b))
        factor = Q(10) * E_q / (Q(2) * area2 * (Q(1) - nu * nu))
        modes = {}
        for idx_local, nid in enumerate(tri):
            modes[2 * nid] = (b[idx_local], Q(0), c[idx_local])
            modes[2 * nid + 1] = (Q(0), c[idx_local], b[idx_local])
        for i_dof, (a_i, d_i, g_i) in modes.items():
            for j_dof, (p_j, q_j, s_j) in modes.items():
                K[i_dof][j_dof] += factor * (
                    a_i * p_j + d_i * q_j
                    + nu * (d_i * p_j + a_i * q_j)
                    + (Q(1) - nu) * g_i * s_j / Q(2))

    F = [Q(0)] * n_dof
    F[49], F[51], F[53] = Q(-2500), Q(-5000), Q(-2500)
    rows = [K[i][6:] + [F[i]] for i in range(6, n_dof)]
    for i, row in enumerate(rows):
        if row[i] <= 0:
            raise EditorError("pivot non positif dans la référence rationnelle")
        for other in rows[i + 1:]:
            if other[i]:
                ratio = other[i] / row[i]
                other[i:] = [v - ratio * w for v, w in zip(other[i:], row[i:])]
    u_mm = [Q(0)] * n_dof
    for i in reversed(range(n_dof - 6)):
        row = rows[i]
        rhs = row[-1] - sum(a * b for a, b in zip(row[i + 1:-1], u_mm[i + 7:]))
        u_mm[i + 6] = rhs / row[i]

    reactions = [
        sum(a * b for a, b in zip(row, u_mm)) - f
        for row, f in zip(K, F)
    ]
    energy_integrated = Q(0)
    stresses_pa = []
    for i, j, k in cells:
        a_e = nodes_mm[j][0] - nodes_mm[i][0]
        b_e = nodes_mm[j][1] - nodes_mm[i][1]
        c_e = nodes_mm[k][0] - nodes_mm[i][0]
        d_e = nodes_mm[k][1] - nodes_mm[i][1]
        det = a_e * d_e - b_e * c_e

        def grad(comp):
            p_v = u_mm[2 * j + comp] - u_mm[2 * i + comp]
            q_v = u_mm[2 * k + comp] - u_mm[2 * i + comp]
            return (d_e * p_v - b_e * q_v) / det, (a_e * q_v - c_e * p_v) / det

        ex, xy = grad(0)
        yx, ey = grad(1)
        gamma = xy + yx
        sx = E_q * (ex + nu * ey) / (Q(1) - nu * nu)
        sy = E_q * (ey + nu * ex) / (Q(1) - nu * nu)
        tau = E_q * gamma / (Q(2) * (Q(1) + nu))
        energy_integrated += (
            Q(10) * abs(det) * (sx * ex + sy * ey + tau * gamma) / Q(4000))
        vm_mpa = math.sqrt(float(sx * sx - sx * sy + sy * sy + Q(3) * tau * tau))
        stresses_pa.append((
            float(sx * Q(1000000)),
            float(sy * Q(1000000)),
            float(tau * Q(1000000)),
            vm_mpa * 1e6,
        ))

    half_work = sum(a * b for a, b in zip(u_mm, F)) / Q(2000)
    if energy_integrated != half_work:
        raise EditorError("énergie intégrée divergente du demi-travail")

    nodes_m = [(float(x / Q(1000)), float(y / Q(1000))) for x, y in nodes_mm]
    disp_m = [
        (float(u_mm[2 * i] / Q(1000)), float(u_mm[2 * i + 1] / Q(1000)))
        for i in range(27)
    ]
    react_n = [
        (float(reactions[2 * i]), float(reactions[2 * i + 1]))
        for i in range(27)
    ]
    return {
        "nodes": nodes_m,
        "cells": cells,
        "disp": disp_m,
        "react": react_n,
        "stress": stresses_pa,
        "energy_J": float(energy_integrated),
    }


def compute_discrete_t3_reference(mesh_path=MSH_PATH):
    """Calcule la référence discrète T3 exacte pour A (210 GPa) et B (70 GPa)."""
    return {
        "A": _solve_discrete_t3_rational(mesh_path, 210000),
        "B": _solve_discrete_t3_rational(mesh_path, 70000),
    }


def _parse_finite_floats(row, expected_cols, section):
    parts = row.split()
    if len(parts) != expected_cols:
        raise EditorError(
            f"section {section} : {expected_cols} colonnes attendues, "
            f"{len(parts)} trouvée(s)")
    values = []
    for tok in parts:
        try:
            val = float(tok)
        except ValueError as err:
            raise EditorError(
                f"section {section} : nombre invalide {tok!r}") from err
        if not math.isfinite(val):
            raise EditorError(
                f"section {section} : valeur non finie refusée ({tok!r})")
        values.append(val)
    return tuple(values)


def _parse_editor_result(text):
    """Analyse stricte d'une sortie `CATORY-EDITOR-RESULT 1` (lecture seule)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != "CATORY-EDITOR-RESULT 1":
        raise EditorError("en-tête CATORY-EDITOR-RESULT 1 attendu")
    idx = 1

    def read_section(name, expected_count):
        nonlocal idx
        if idx >= len(lines):
            raise EditorError(f"section {name} manquante")
        parts = lines[idx].split()
        if len(parts) != 2 or parts[0] != name:
            raise EditorError(f"section {name} invalide : {lines[idx]!r}")
        try:
            count = int(parts[1])
        except ValueError as err:
            raise EditorError(
                f"effectif invalide pour {name} : {parts[1]!r}") from err
        if count != expected_count:
            raise EditorError(
                f"section {name} : effectif {expected_count} attendu, "
                f"{count} trouvé")
        idx += 1
        if idx + count > len(lines):
            raise EditorError(f"section {name} tronquée")
        rows = lines[idx:idx + count]
        idx += count
        return rows

    nodes = [
        _parse_finite_floats(row, 2, "NODES")
        for row in read_section("NODES", 27)
    ]
    cells = []
    for row in read_section("CELLS", 32):
        parts = row.split()
        if len(parts) != 3:
            raise EditorError(f"section CELLS : 3 indices attendus ({row!r})")
        try:
            cells.append(tuple(int(tok) for tok in parts))
        except ValueError as err:
            raise EditorError(
                f"section CELLS : indice non entier ({row!r})") from err

    if idx >= len(lines):
        raise EditorError("ligne SOLVE manquante")
    solve_parts = lines[idx].split()
    if len(solve_parts) != 3 or solve_parts[0] != "SOLVE":
        raise EditorError(f"ligne SOLVE invalide : {lines[idx]!r}")
    try:
        iters = int(solve_parts[1])
        residual = float(solve_parts[2])
    except ValueError as err:
        raise EditorError(f"ligne SOLVE non numérique : {lines[idx]!r}") from err
    if iters < 0 or not math.isfinite(residual) or residual < 0.0:
        raise EditorError(f"ligne SOLVE invalide : {lines[idx]!r}")
    idx += 1

    disps = [
        _parse_finite_floats(row, 2, "DISPLACEMENTS")
        for row in read_section("DISPLACEMENTS", 27)
    ]
    reacts = [
        _parse_finite_floats(row, 2, "REACTIONS")
        for row in read_section("REACTIONS", 27)
    ]
    stresses = [
        _parse_finite_floats(row, 4, "STRESSES")
        for row in read_section("STRESSES", 32)
    ]
    if idx >= len(lines) or lines[idx] != "END":
        raise EditorError("marqueur END manquant")
    if idx + 1 != len(lines):
        raise EditorError("contenu superflu après END")
    return {
        "nodes": nodes,
        "cells": cells,
        "iters": iters,
        "residual": residual,
        "disp": disps,
        "react": reacts,
        "stress": stresses,
    }


def verify_cantilever_ab_results(
    result_a_text,
    result_b_text,
    *,
    mesh_path=MSH_PATH,
    reference=None,
    rel_tol=DISCRETE_T3_REL_TOL,
    stress_rel_tol=DISCRETE_T3_STRESS_REL_TOL,
    eq_tol=DISCRETE_T3_EQUILIBRIUM_ABS_TOL,
    solve_res_tol=DISCRETE_T3_SOLVE_RESIDUAL_TOL,
):
    """Contrôle absolu et relatif des sorties A (acier) et B (aluminium).

    Compare à la référence discrète T3 exacte en rationnels (non expérimentale) :
    - géométrie (27 nœuds) et connectivité (32 triangles) identiques au `.msh` ;
    - ligne SOLVE cohérente (`iters >= 1`, résidu fini `<= solve_res_tol`) ;
    - déplacements nuls à l'encastrement (nœuds 1..3) ;
    - ratio u_B / u_A == 3.0 et écart absolu sur les 48 DDL libres ;
    - flèches absolues uy aux nœuds 25, 26, 27 et énergie de déformation ;
    - contraintes absolues des 32 cellules (sx, sy, tau_xy, von Mises en Pa) ;
    - équilibre global en forces (Rx=0, Ry=+10 000 N), moment (+10 000 N·m) et
      54 composantes nodales des réactions contre la référence discrète T3.
    """
    ref = reference if reference is not None else compute_discrete_t3_reference(
        mesh_path)
    res_a = _parse_editor_result(result_a_text)
    res_b = _parse_editor_result(result_b_text)

    for label, res in (("A", res_a), ("B", res_b)):
        if res["iters"] < 1:
            raise EditorError(
                f"itérations SOLVE ({label}) incohérentes : {res['iters']} "
                "(au moins 1 itération PCG attendue sur ce cas chargé)")
        if not (res["residual"] <= solve_res_tol):
            raise EditorError(
                f"résidu SOLVE ({label}) trop élevé : "
                f"{res['residual']:.3e} > {solve_res_tol:.1e}")
        if res["cells"] != ref[label]["cells"]:
            raise EditorError(
                f"connectivité ({label}) incohérente avec la référence T3")
        for idx_n, ((gx, gy), (rx, ry)) in enumerate(
                zip(res["nodes"], ref[label]["nodes"]), start=1):
            if not (abs(gx - rx) <= 1e-12 and abs(gy - ry) <= 1e-12):
                raise EditorError(
                    f"coordonnées du nœud {idx_n} ({label}) incohérentes")
        for clamp_idx in range(3):
            ux, uy = res["disp"][clamp_idx]
            if not (abs(ux) <= 1e-12 and abs(uy) <= 1e-12):
                raise EditorError(
                    f"déplacement non nul à l'encastrement nœud "
                    f"{clamp_idx + 1} ({label})")

    max_ratio_err = 0.0
    max_dof_a_err = 0.0
    max_dof_b_err = 0.0
    checked_dofs = 0
    for node_idx in range(3, 27):
        for comp in (0, 1):
            va = res_a["disp"][node_idx][comp]
            vb = res_b["disp"][node_idx][comp]
            ra = ref["A"]["disp"][node_idx][comp]
            rb = ref["B"]["disp"][node_idx][comp]
            err_a = abs(va - ra) / abs(ra)
            err_b = abs(vb - rb) / abs(rb)
            if not (err_a <= rel_tol):
                raise EditorError(
                    f"déplacement absolu (A) nœud {node_idx + 1} hors "
                    f"référence discrète T3 ({err_a:.3e} > {rel_tol:.1e})")
            if not (err_b <= rel_tol):
                raise EditorError(
                    f"déplacement absolu (B) nœud {node_idx + 1} hors "
                    f"référence discrète T3 ({err_b:.3e} > {rel_tol:.1e})")
            ratio_err = abs((vb / va) - 3.0) / 3.0
            if not (ratio_err <= rel_tol):
                raise EditorError(
                    f"ratio u_B/u_A hors tolérance ({ratio_err:.3e})")
            max_dof_a_err = max(max_dof_a_err, err_a)
            max_dof_b_err = max(max_dof_b_err, err_b)
            max_ratio_err = max(max_ratio_err, ratio_err)
            checked_dofs += 1
    if checked_dofs != 48:
        raise EditorError(f"48 DDL libres attendus, {checked_dofs} contrôlé(s)")

    max_uy_a_err = max(
        abs(res_a["disp"][nid - 1][1] - ref_val) / abs(ref_val)
        for nid, ref_val in zip(
            DISCRETE_T3_REF_TIP_NODE_IDS, DISCRETE_T3_REF_TIP_UY_STEEL_M))
    max_uy_b_err = max(
        abs(res_b["disp"][nid - 1][1] - ref_val) / abs(ref_val)
        for nid, ref_val in zip(
            DISCRETE_T3_REF_TIP_NODE_IDS, DISCRETE_T3_REF_TIP_UY_ALUMINUM_M))

    energy_a = 0.5 * math.fsum(
        fy * res_a["disp"][nid - 1][1]
        for nid, fy in zip(
            DISCRETE_T3_REF_TIP_NODE_IDS, DISCRETE_T3_REF_TIP_FORCES_Y_N))
    energy_b = 0.5 * math.fsum(
        fy * res_b["disp"][nid - 1][1]
        for nid, fy in zip(
            DISCRETE_T3_REF_TIP_NODE_IDS, DISCRETE_T3_REF_TIP_FORCES_Y_N))
    err_ea = abs(energy_a - ref["A"]["energy_J"]) / ref["A"]["energy_J"]
    err_eb = abs(energy_b - ref["B"]["energy_J"]) / ref["B"]["energy_J"]
    if not (err_ea <= rel_tol and err_eb <= rel_tol):
        raise EditorError(
            f"énergie de déformation hors référence discrète T3 "
            f"(err A={err_ea:.3e}, err B={err_eb:.3e})")

    max_stress_err_pa = {}
    for label, res in (("A", res_a), ("B", res_b)):
        expected_rows = ref[label]["stress"]
        scale_pa = max(abs(v) for row in expected_rows for v in row)
        limit_pa = stress_rel_tol * scale_pa
        comp_errors = [
            max(
                abs(got[c] - exp[c])
                for got, exp in zip(res["stress"], expected_rows))
            for c in range(4)
        ]
        worst_pa = max(comp_errors)
        if not (worst_pa <= limit_pa):
            raise EditorError(
                f"contraintes des 32 cellules ({label}) hors référence "
                f"discrète T3 (erreur max {worst_pa:.3e} Pa > {limit_pa:.3e} Pa)")
        max_stress_err_pa[label] = worst_pa

    moments = {}
    max_react_err_n = {}
    for label, res in (("A", res_a), ("B", res_b)):
        rx = math.fsum(r[0] for r in res["react"])
        ry = math.fsum(r[1] for r in res["react"])
        mz = math.fsum(
            x * r_y - y * r_x
            for (x, y), (r_x, r_y) in zip(res["nodes"], res["react"]))
        if not (abs(rx) <= eq_tol and abs(ry - abs(TOTAL_FORCE_N)) <= eq_tol):
            raise EditorError(
                f"équilibre des forces ({label}) violé : Rx={rx}, Ry={ry}")
        if not (abs(mz - DISCRETE_T3_REF_CLAMP_MOMENT_NM) <= eq_tol):
            raise EditorError(
                f"moment à l'encastrement ({label}) hors tolérance : "
                f"{mz} N·m (attendu +{DISCRETE_T3_REF_CLAMP_MOMENT_NM} N·m)")
        moments[label] = mz
        worst_r = 0.0
        for node_idx, ((gx, gy), (rx_ref, ry_ref)) in enumerate(
                zip(res["react"], ref[label]["react"]), start=1):
            ex = abs(gx - rx_ref)
            ey = abs(gy - ry_ref)
            if not (ex <= eq_tol and ey <= eq_tol):
                raise EditorError(
                    f"réaction nodale ({label}) nœud {node_idx} hors "
                    f"référence discrète T3 (écarts Rx={ex:.3e} N, "
                    f"Ry={ey:.3e} N > {eq_tol:.1e} N)")
            worst_r = max(worst_r, ex, ey)
        max_react_err_n[label] = worst_r

    return {
        "max_ratio_err": max_ratio_err,
        "max_dof_a_rel_err": max_dof_a_err,
        "max_dof_b_rel_err": max_dof_b_err,
        "max_uy_a_rel_err": max_uy_a_err,
        "max_uy_b_rel_err": max_uy_b_err,
        "energy_a_J": energy_a,
        "energy_b_J": energy_b,
        "energy_a_rel_err": err_ea,
        "energy_b_rel_err": err_eb,
        "max_stress_a_abs_err_Pa": max_stress_err_pa["A"],
        "max_stress_b_abs_err_Pa": max_stress_err_pa["B"],
        "max_react_a_abs_err_N": max_react_err_n["A"],
        "max_react_b_abs_err_N": max_react_err_n["B"],
        "peak_vm_ref_Pa": max(row[3] for row in ref["A"]["stress"]),
        "moment_a_Nm": moments["A"],
        "moment_b_Nm": moments["B"],
    }


if __name__ == "__main__":
    sys.exit(main())
