#!/usr/bin/env python3
"""Preuve GLB 3D scientifique Catory à partir de l'exemple solide réel.

Usage depuis la racine du dépôt :

    python3 ui/glb/run.py [--output DOSSIER] [--amplification 100]

Le calcul réel utilise le Blood `solid` via l'API Python `catory.SolidModel`
sur la géométrie de `python/examples/solid_tension.py` (barre d'acier
1 m x 0,1 m x 0,1 m, E = 210 GPa, nu = 0,3, trois tractions réelles 25, 50 et
100 MPa). Le processus prend lui-même `/tmp/catory-heavy.lock` en mode exclusif
non bloquant avec attente bornée ; ne pas le préfixer par `flock`.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import struct
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = str(REPO_ROOT / "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.glb import glb  # noqa: E402
from ui.glb.glb import GlbError  # noqa: E402

HEAVY_LOCK = Path("/tmp/catory-heavy.lock")
LOCK_POLL_S = 0.05
DEFAULT_OUTPUT = REPO_ROOT / "ui" / "glb" / "out"
DEFAULT_AMPLIFICATION = 100.0

LENGTH_M = 1.0
WIDTH_M = 0.1
HEIGHT_M = 0.1
NX, NY, NZ = 10, 2, 2
YOUNG_PA = 210e9
POISSON = 0.3
AREA_M2 = WIDTH_M * HEIGHT_M
STATES = (
    ("state-025", "Palier 25 MPa", 25e6),
    ("state-050", "Palier 50 MPa", 50e6),
    ("state-100", "Palier 100 MPa", 100e6),
)
SOURCE_FILE = "python/examples/solid_tension.py"


class ExportError(RuntimeError):
    """Erreur d'export signalée en français avec un code non nul."""


class ExportBusy(ExportError):
    """Verrou partagé occupé au-delà du délai borné."""


@contextmanager
def heavy_lock(lock_path=None, timeout=60.0, poll=LOCK_POLL_S):
    """Prend le verrou partagé une seule fois, sans jamais le supprimer."""
    path = Path(lock_path) if lock_path is not None else HEAVY_LOCK
    if timeout < 0.0 or not math.isfinite(timeout):
        raise ExportError("délai de verrou invalide")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a+", encoding="utf-8")
    except OSError as error:
        raise ExportError(f"verrou partagé inaccessible : {error}") from error
    import fcntl
    import errno
    started = time.perf_counter()
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                    raise ExportError(
                        f"verrou partagé inaccessible : {error}") from error
                remaining = timeout - (time.perf_counter() - started)
                if remaining <= 0.0:
                    raise ExportBusy(
                        "calcul déjà en cours : le verrou partagé est occupé") from None
                time.sleep(min(poll, remaining))
        waited = time.perf_counter() - started
        try:
            yield waited
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _finite_vector(value, label, count=3):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ExportError(f"{label} de mauvaise taille")
    result = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise ExportError(f"{label} non numérique")
        number = float(component)
        if not math.isfinite(number):
            raise ExportError(f"{label} non fini")
        result.append(number)
    return result


def make_mesh():
    import catory
    return catory.box(LENGTH_M, WIDTH_M, HEIGHT_M, NX, NY, NZ)


def solve_real_states(binary=None, timeout=60.0):
    """Résout réellement les trois paliers avec Blood `solid` via catory."""
    import catory
    mesh = make_mesh()
    points = [tuple(float(value) for value in point) for point in mesh.points]
    cells = [tuple(int(node) for node in cell) for cell in mesh.cells]
    driven = set(mesh.nodes("xmin"))
    states = []
    for state_id, label, traction_pa in STATES:
        model = catory.SolidModel(mesh, YOUNG_PA, POISSON)
        model.fix("xmin", ux=0.0)
        model.fix("ymin", uy=0.0)
        model.fix("zmin", uz=0.0)
        model.traction("xmax", tx=traction_pa)
        result = model.solve(binary=binary, timeout=timeout)
        if len(result.displacement) != len(points):
            raise ExportError(
                f"{state_id} : déplacement de taille inattendue")
        displacements = [
            _finite_vector(pair, f"{state_id} nœud {index}")
            for index, pair in enumerate(result.displacement)
        ]
        reaction_sum = sum(result.reaction[node][0] for node in driven)
        if not math.isfinite(reaction_sum):
            raise ExportError(f"{state_id} : réaction non finie")
        max_u = max(math.sqrt(sum(value * value for value in vector))
                    for vector in displacements)
        states.append({
            "id": state_id,
            "label": label,
            "traction_pa": traction_pa,
            "applied_force_n": traction_pa * AREA_M2,
            "displacement": displacements,
            "max_displacement_m": max_u,
            "exact_max_elongation_m": traction_pa * LENGTH_M / YOUNG_PA,
            "iterations": result.iterations,
            "residual": result.residual,
            "reaction_sum_x_n": reaction_sum,
        })
    return points, cells, states


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _max_errors(actual, expected):
    max_abs = 0.0
    max_rel = 0.0
    for got, want in zip(actual, expected):
        for left, right in zip(got, want):
            error = abs(left - right)
            max_abs = max(max_abs, error)
            max_rel = max(max_rel, error / max(1.0, abs(right)))
    return max_abs, max_rel


def _validate_state(state, node_count):
    if not isinstance(state, dict):
        raise ExportError("état invalide")
    state_id = state.get("id")
    if not isinstance(state_id, str) or not state_id or any(
            character in state_id for character in "/\\ \t\r\n"):
        raise ExportError(f"identifiant d'état invalide : {state_id!r}")
    displacement = state.get("displacement")
    if not isinstance(displacement, (list, tuple)) or len(displacement) != node_count:
        raise ExportError(f"{state_id} : déplacement de mauvaise taille")
    clean = [
        _finite_vector(vector, f"{state_id} nœud {index}")
        for index, vector in enumerate(displacement)
    ]
    return state_id, clean


def _pose_metadata(state, amplification):
    metadata = {
        "format": "catory-glb-scientific-1",
        "units": "m",
        "axes": "glTF Y-up droitier : (X, Y, Z) = (x, z, -y) Catory, det = +1",
        "amplification": amplification,
        "amplified": True,
        "position_definition": "reference + amplification * solver_displacement",
        "source_example": SOURCE_FILE,
        "source_solver": "Catory Blood solid via catory.SolidModel",
        "state": {
            "id": state["id"],
            "label": state.get("label", state["id"]),
            "traction_pa": state.get("traction_pa"),
            "applied_force_n": state.get("applied_force_n"),
            "max_real_displacement_m": state.get("max_displacement_m"),
            "max_amplified_displacement_m": (
                None if state.get("max_displacement_m") is None
                else state["max_displacement_m"] * amplification),
            "iterations": state.get("iterations"),
            "residual": state.get("residual"),
            "reaction_sum_x_n": state.get("reaction_sum_x_n"),
        },
    }
    return metadata


def _check_concordance(states_expected, decoded_points):
    max_abs, max_rel = _max_errors(decoded_points, states_expected)
    if max_abs > 1e-6 or max_rel > 1e-6:
        raise ExportError(
            f"concordance float32 insuffisante : abs={max_abs!r} rel={max_rel!r}")
    return max_abs, max_rel


def build_exports(points, cells, states, output_dir, *,
                  amplification=DEFAULT_AMPLIFICATION,
                  timing=None, environment=None, run_started=None):
    """Écrit les GLB statiques, le GLB animé et proof.json, puis les vérifie."""
    if isinstance(amplification, bool) or not isinstance(amplification, (int, float)):
        raise ExportError("l'amplification doit être un nombre")
    amplification = float(amplification)
    if not math.isfinite(amplification) or amplification <= 0.0:
        raise ExportError("l'amplification doit être finie et strictement positive")
    if not states:
        raise ExportError("aucun état réel à exporter")
    clean_points = []
    for index, point in enumerate(points):
        clean_points.append(tuple(_finite_vector(point, f"nœud {index}")))
    node_count = len(clean_points)
    clean_states = []
    seen_ids = set()
    for state in states:
        state_id, displacement = _validate_state(state, node_count)
        if state_id in seen_ids:
            raise ExportError(f"identifiant d'état dupliqué : {state_id}")
        seen_ids.add(state_id)
        clean = dict(state)
        clean["displacement"] = displacement
        clean_states.append(clean)
    try:
        used_nodes, triangles, reference_volume = glb.surface_mesh(
            clean_points, cells)
    except GlbError as error:
        raise ExportError(f"surface impossible : {error}") from error

    output_path = Path(output_dir)
    export_started = time.perf_counter()
    reference_gltf = [glb.to_gltf(clean_points[node]) for node in used_nodes]
    state_reports = []
    glb_files = []
    pending_files = []

    animation_targets = []
    animation_states = []
    for state in clean_states:
        displacement = state["displacement"]
        static_expected = []
        delta_expected = []
        for local, node in enumerate(used_nodes):
            reference = reference_gltf[local]
            delta_gltf = glb.to_gltf(displacement[node])
            delta = tuple(amplification * value for value in delta_gltf)
            delta_expected.append(delta)
            static_expected.append(tuple(
                reference[axis] + delta[axis] for axis in range(3)))
        animation_targets.append(delta_expected)
        animation_states.append(state)
        metadata = _pose_metadata(state, amplification)
        metadata["surface"] = {
            "catory_nodes": len(clean_points),
            "catory_tetrahedra": len(cells),
            "surface_vertices": len(used_nodes),
            "surface_triangles": len(triangles),
        }
        payload = glb.encode_static_glb(
            f"catory-{state['id']}", static_expected, triangles, metadata,
            extras={"catory_nodes": used_nodes})
        filename = f"solid-tension-{state['id']}.glb"
        decoded = glb.decode_static_glb(payload)
        max_abs, max_rel = _check_concordance(
            static_expected, decoded["positions"])
        if decoded["signed_volume_m3"] <= 0.0:
            raise ExportError(f"{state['id']} : orientation sortante invalide")
        if decoded["document"]["nodes"][0].get("extras", {}).get(
                "catory_nodes") != used_nodes:
            raise ExportError(f"{state['id']} : correspondance des nœuds absente")
        max_solver_error = None
        if state.get("exact_max_elongation_m") is not None:
            max_solver_error = abs(
                max(abs(v[0]) for v in displacement)
                - state["exact_max_elongation_m"])
        report = {
            "id": state["id"],
            "label": state.get("label", state["id"]),
            "file": filename,
            "bytes": len(payload),
            "sha256": _sha256(payload),
            "traction_pa": state.get("traction_pa"),
            "applied_force_n": state.get("applied_force_n"),
            "max_real_displacement_m": state.get("max_displacement_m"),
            "max_amplified_displacement_m": (
                None if state.get("max_displacement_m") is None
                else state["max_displacement_m"] * amplification),
            "exact_max_elongation_m": state.get("exact_max_elongation_m"),
            "solver_abs_error_vs_exact_max_elongation_m": max_solver_error,
            "iterations": state.get("iterations"),
            "residual": state.get("residual"),
            "reaction_sum_x_n": state.get("reaction_sum_x_n"),
            "glb_float32_max_abs_error_m": max_abs,
            "glb_float32_max_rel_error": max_rel,
            "signed_volume_m3": decoded["signed_volume_m3"],
            "surface_vertices": len(used_nodes),
            "surface_triangles": len(triangles),
        }
        state_reports.append(report)
        pending_files.append((filename, payload))
        glb_files.append({
            "file": filename, "bytes": len(payload), "sha256": report["sha256"]})

    animation_metadata = {
        "format": "catory-glb-morph-animation-1",
        "units": "m",
        "axes": "glTF Y-up droitier : (X, Y, Z) = (x, z, -y) Catory, det = +1",
        "amplification": amplification,
        "base_positions": "reference (undeformed mesh)",
        "morph_target_definition": "amplification * real solver displacement",
        "interpolation": "STEP",
        "physical_interpolation_claimed": False,
        "note": "Les cibles et poids ne montrent que les états réellement résolus ; aucune cinématique interpolée n'est revendiquée.",
        "source_example": SOURCE_FILE,
        "states": [report["id"] for report in state_reports],
    }
    state_count = len(clean_states)
    times = [float(index) for index in range(state_count + 1)]
    weights = [
        [1.0 if row == column else 0.0 for column in range(state_count)]
        for row in range(state_count)
    ]
    weights.append(list(weights[-1]))
    hold_interval = [float(state_count - 1), float(state_count)]
    animation_metadata["hold_last_state_s"] = hold_interval
    animation_payload = glb.encode_morph_glb(
        "catory-solid-tension-etats-reels", reference_gltf,
        animation_targets, triangles, animation_metadata,
        times, weights, extras={"catory_nodes": used_nodes})
    animation_name = "solid-tension-animation.glb"
    animation_decoded = glb.decode_morph_glb(animation_payload)
    base_abs, base_rel = _check_concordance(
        reference_gltf, animation_decoded["positions"])
    target_errors = [
        _check_concordance(expected, got) for expected, got in zip(
            animation_targets, animation_decoded["targets"])
    ]
    timeline = animation_decoded["timeline"]
    for index, step in enumerate(timeline):
        expected_weights = weights[index]
        if step["weights"] != tuple(expected_weights):
            raise ExportError("poids d'animation relus incohérents")
    if len(animation_decoded["targets"]) != len(clean_states):
        raise ExportError("nombre de cibles d'animation incohérent")
    pending_files.append((animation_name, animation_payload))
    glb_files.append({
        "file": animation_name,
        "bytes": len(animation_payload),
        "sha256": _sha256(animation_payload),
    })
    animation_report = {
        "file": animation_name,
        "bytes": len(animation_payload),
        "sha256": _sha256(animation_payload),
        "targets": len(clean_states),
        "interpolation": "STEP",
        "physical_interpolation_claimed": False,
        "times_s": times,
        "weights": weights,
        "hold_interval_s": hold_interval,
        "base_float32_max_abs_error_m": base_abs,
        "base_float32_max_rel_error": base_rel,
        "target_float32_max_abs_error_m": max(error[0] for error in target_errors),
        "target_float32_max_rel_error": max(error[1] for error in target_errors),
        "base_signed_volume_m3": animation_decoded["signed_volume_m3"],
    }

    export_seconds = time.perf_counter() - export_started
    timing = dict(timing or {})
    timing["export_seconds"] = export_seconds
    if run_started is not None:
        timing["total_seconds"] = time.perf_counter() - run_started
    elif "total_seconds" not in timing:
        timing["total_seconds"] = export_seconds + timing.get("solve_seconds", 0.0)
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    proof = {
        "format": "catory-glb-proof-1",
        "source": {
            "file": SOURCE_FILE,
            "example": "barre d'acier 1 m x 0,1 m x 0,1 m en traction uniaxiale",
            "solver": "build/solid Blood via catory.SolidModel",
            "young_pa": YOUNG_PA,
            "poisson": POISSON,
            "mesh_divisions": [NX, NY, NZ],
            "load_states_pa": [state[2] for state in STATES],
            "load_application": "traction tx sur le bord xmax, symétries xmin/ymin/zmin",
        },
        "units": "m",
        "axes": {
            "catory": "x, y, z (Z vertical, mètres)",
            "gltf": "Y-up droitier",
            "mapping": "(X, Y, Z)_gltf = (x, z, -y)_catory",
            "determinant": 1.0,
            "inverse": "(x, y, z)_catory = (X, -Z, Y)_gltf",
        },
        "amplification": {
            "factor": amplification,
            "formula": "position_gltf = reference_gltf + factor * displacement_gltf",
            "applies_to": "GLB statiques déformés et cibles de morphing",
        },
        "mesh": {
            "catory_nodes": len(clean_points),
            "catory_tetrahedra": len(cells),
            "surface_vertices": len(used_nodes),
            "surface_triangles": len(triangles),
            "reference_volume_m3": reference_volume,
            "triangle_orientation": "normales sortantes, volume signé positif",
        },
        "states": state_reports,
        "animation": animation_report,
        "files": glb_files,
        "timing": timing,
        "memory": {
            "rss_self_kib": rss_self,
            "rss_children_kib": rss_children,
            "measure": "resource.getrusage, ru_maxrss en Kio sur Linux",
        },
        "environment": environment or {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "limits": [
            "preuve locale hors ligne, aucune dépendance hors bibliothèque standard et API catory du dépôt",
            "GLB statiques et animés : géométrie de surface tétraédrique uniquement, sans normales stockées (le client calcule des normales plates)",
            "amplification visuelle explicite ; les positions GLB ne sont pas des positions physiques non amplifiées",
            "animation STEP entre états réellement résolus, aucune interpolation physique revendiquée",
            "exemple linéaire élastique 3D à maillage grossier, sans estimation d'erreur de discrétisation",
        ],
    }
    proof_bytes = json.dumps(
        proof, ensure_ascii=False, indent=2, sort_keys=True,
        allow_nan=False).encode("utf-8") + b"\n"
    pending_files.append(("proof.json", proof_bytes))
    # Publication uniquement après validation complète de tous les contenus.
    output_path.mkdir(parents=True, exist_ok=True)
    for filename, payload in pending_files:
        _atomic_write(output_path / filename, payload)
    return proof


def export_solid_tension(output_dir=DEFAULT_OUTPUT, *, binary=None,
                         amplification=DEFAULT_AMPLIFICATION,
                         timeout=60.0, lock_path=None):
    """Résout réellement, exporte et prouve les GLB ; retourne (proof, états)."""
    started = time.perf_counter()
    with heavy_lock(lock_path=lock_path, timeout=timeout) as lock_wait:
        solve_started = time.perf_counter()
        points, cells, states = solve_real_states(
            binary=binary, timeout=timeout)
        solve_seconds = time.perf_counter() - solve_started
    timing = {
        "lock_wait_seconds": lock_wait,
        "solve_seconds": solve_seconds,
    }
    proof = build_exports(
        points, cells, states, output_dir, amplification=amplification,
        timing=timing, run_started=started)
    return proof, states


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 ui/glb/run.py",
        description="Preuve GLB 3D scientifique Catory (Blood solid réel).")
    parser.add_argument(
        "--output", default=None, metavar="DOSSIER",
        help="dossier de sortie ignoré par Git (défaut : ui/glb/out)")
    parser.add_argument(
        "output_positional", nargs="?", default=None, metavar="DOSSIER",
        help="alias positionnel historique de --output")
    parser.add_argument(
        "--amplification", type=float, default=DEFAULT_AMPLIFICATION,
        help="facteur d'amplification visuelle explicite (défaut : 100)")
    parser.add_argument(
        "--binary", default=None,
        help="chemin du binaire Blood solid (défaut : solid/build/solid)")
    parser.add_argument(
        "--timeout", type=float, default=60.0,
        help="délai maximal d'attente du verrou et du solveur (s)")
    args = parser.parse_args(argv)
    if args.output is not None and args.output_positional is not None:
        parser.error("donnez --output DOSSIER ou DOSSIER, pas les deux")
    output = (args.output if args.output is not None
              else args.output_positional if args.output_positional is not None
              else str(DEFAULT_OUTPUT))
    try:
        export_solid_tension(
            output, binary=args.binary,
            amplification=args.amplification, timeout=args.timeout)
    except (ExportError, GlbError) as error:
        print(f"erreur : {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001
        print(f"erreur : {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
