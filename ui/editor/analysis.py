"""Analyse modale 2D, flambement linéaire 2D et dynamique transitoire opt-in.

Le module est strictement en lecture seule : il valide un ``EditorModel``,
le convertit vers l'API ``catory.Mesh`` / ``solve_modal_2d`` /
``solve_buckling_2d`` / ``solve_transient_2d`` sans modifier le modèle, et
renvoie directement les objets de résultat de ``catory``. Les appuis non
homogènes, les matériaux hétérogènes, l'axisymétrique et les chargements
thermiques en flambement ou en dynamique transitoire sont refusés
explicitement avant tout appel au solveur.
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import catory  # noqa: E402

from .model import ModelError  # noqa: E402

MIN_NORMAL = sys.float_info.min
_MODAL_LABEL = "analyse modale 2D"
_BUCKLING_LABEL = "flambement linéaire 2D"
_TRANSIENT_LABEL = "analyse dynamique transitoire 2D"


def _positive_number(value, label):
    """Valide un nombre réel strictement positif et fini, sans formatage."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(
            f"{label} doit être un nombre ({type(value).__name__})")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ModelError(
            f"{label} doit être un nombre fini ({type(value).__name__})"
        ) from None
    if not math.isfinite(number):
        raise ModelError(
            f"{label} doit être un nombre fini ({type(value).__name__})")
    if not number > 0.0:
        raise ModelError(f"{label} doit être strictement positif")
    return number


def _nonnegative_number(value, label):
    """Valide un nombre réel fini positif ou nul, sans formatage."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(
            f"{label} doit être un nombre ({type(value).__name__})")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ModelError(
            f"{label} doit être un nombre fini ({type(value).__name__})"
        ) from None
    if not math.isfinite(number):
        raise ModelError(
            f"{label} doit être un nombre fini ({type(value).__name__})")
    if number < 0.0:
        raise ModelError(f"{label} doit être supérieur ou égal à 0")
    return 0.0 if number == 0.0 else number


def _finite_number(value, label):
    """Valide un nombre réel fini, sans formatage de la valeur fautive."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(
            f"{label} doit être un nombre ({type(value).__name__})")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ModelError(
            f"{label} doit être un nombre fini ({type(value).__name__})"
        ) from None
    if not math.isfinite(number):
        raise ModelError(
            f"{label} doit être un nombre fini ({type(value).__name__})")
    return 0.0 if number == 0.0 else number


def _mode_count(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelError(
            f"n_modes doit être un entier strictement positif "
            f"({type(value).__name__})")
    if value < 1:
        raise ModelError("n_modes doit être supérieur ou égal à 1")
    return value


def _step_count(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelError(
            f"n_steps doit être un entier strictement positif "
            f"({type(value).__name__})")
    if value < 1:
        raise ModelError("n_steps doit être supérieur ou égal à 1")
    if value > 100000:
        raise ModelError("n_steps doit être inférieur ou égal à 100000")
    return value


def _check_material(model, label):
    assignments = getattr(model, "material_assignments", ()) or ()
    groups = getattr(model, "material_groups", ()) or ()
    try:
        heterogeneous = len(assignments) > 0 or len(groups) > 0
    except TypeError:
        heterogeneous = bool(assignments or groups)
    if heterogeneous:
        raise ModelError(
            f"{label} : matériaux hétérogènes non supportés "
            "(un matériau homogène unique est requis)")


def _validate_analysis_model(model, label):
    validate = getattr(model, "validate", None)
    if not callable(validate):
        raise ModelError(f"{label} : modèle EditorModel attendu")
    try:
        validate()
    except ModelError:
        if getattr(model, "hypothesis", None) == "axisymmetric":
            raise ModelError(
                f"{label} : hypothèse axisymmetric (axisymétrique) "
                "non supportée") from None
        raise
    hypothesis = getattr(model, "hypothesis", None)
    if hypothesis == "axisymmetric":
        raise ModelError(
            f"{label} : hypothèse axisymmetric (axisymétrique) non supportée")
    if hypothesis not in ("plane_stress", "plane_strain"):
        raise ModelError(
            f"{label} : hypothèse 2D non supportée "
            f"({type(hypothesis).__name__})")
    _check_material(model, label)
    if not isinstance(getattr(model, "nodes", None), (list, tuple)):
        raise ModelError(f"{label} : liste de nœuds absente")
    if not isinstance(getattr(model, "triangles", None), (list, tuple)):
        raise ModelError(f"{label} : liste de triangles absente")


def _node_index(model, label):
    """Table ``node.id -> index 0-based``, indépendante de la numérotation."""
    index = {}
    for position, node in enumerate(model.nodes):
        ident = getattr(node, "id", None)
        if isinstance(ident, bool) or not isinstance(ident, int):
            raise ModelError(
                f"{label} : identifiant de nœud invalide "
                f"({type(ident).__name__})")
        if ident in index:
            raise ModelError(f"{label} : identifiant de nœud en double")
        index[ident] = position
    if not index:
        raise ModelError(f"{label} : le modèle ne contient aucun nœud")
    return index


def _build_mesh(model, label, index):
    points = []
    for node in model.nodes:
        x = _finite_number(getattr(node, "x_m", None), "coordonnée x")
        y = _finite_number(getattr(node, "y_m", None), "coordonnée y")
        points.append((x, y))
    cells = []
    for triangle in model.triangles:
        corners = []
        for raw in (triangle.n1, triangle.n2, triangle.n3):
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ModelError(
                    f"{label} : sommet de triangle invalide "
                    f"({type(raw).__name__})")
            position = index.get(raw)
            if position is None:
                raise ModelError(
                    f"{label} : triangle référencant un nœud inconnu")
            corners.append(position)
        if len(set(corners)) != 3:
            raise ModelError(f"{label} : triangle à sommets répétés")
        (x1, y1), (x2, y2), (x3, y3) = (
            points[corners[0]], points[corners[1]], points[corners[2]])
        cross = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        if not math.isfinite(cross) or cross == 0.0:
            raise ModelError(f"{label} : triangle dégénéré ou non fini")
        if cross < 0.0:
            corners[1], corners[2] = corners[2], corners[1]
        cells.append(tuple(corners))
    if not cells:
        raise ModelError(f"{label} : le modèle ne contient aucun triangle")
    try:
        return catory.Mesh(points, cells)
    except catory.ModelError as error:
        raise ModelError(f"{label} : maillage incompatible : {error}") from None
    except (TypeError, ValueError) as error:
        raise ModelError(
            f"{label} : maillage incompatible ({type(error).__name__})"
        ) from None


def _fixed_dofs(model, index, label):
    fixed = []
    fixed_set = set()
    for item in getattr(model, "constraints", ()):
        node_id = getattr(item, "node", None)
        if isinstance(node_id, bool) or not isinstance(node_id, int):
            raise ModelError(f"{label} : nœud de contrainte invalide")
        position = index.get(node_id)
        if position is None:
            raise ModelError(f"{label} : contrainte sur un nœud inconnu")
        axis = getattr(item, "axis", None)
        if axis not in ("x", "y"):
            raise ModelError(f"{label} : axe de contrainte invalide")
        value = _finite_number(
            getattr(item, "value_m", None), f"{label} : déplacement imposé")
        if value != 0.0:
            raise ModelError(
                f"{label} : seuls les déplacements prescrits homogènes "
                "(u=0) sont supportés")
        key = (position, axis)
        if key not in fixed_set:
            fixed_set.add(key)
            fixed.append(key)
    return fixed, fixed_set


def build_analysis_mesh(model):
    """Construit le maillage ``catory.Mesh`` 2D associé à un ``EditorModel``.

    Les nœuds conservent l'ordre du modèle et la table ``node.id -> index``
    est utilisée pour les triangles, y compris avec des identifiants non
    contigus. L'orientation de chaque triangle est rendue positive pour les
    solveurs T3. Le modèle n'est jamais modifié.
    """
    label = "conversion du modèle"
    _validate_analysis_model(model, label)
    index = _node_index(model, label)
    return _build_mesh(model, label, index)


def _wrap_catory_error(error, label):
    if isinstance(error, catory.ModelError):
        return ModelError(str(error))
    return ModelError(f"{label} impossible : {error}")


def run_modal_analysis(model, *, density_kg_m3, n_modes=4,
                       mass_formulation="consistent"):
    """Lance l'analyse modale 2D T3 d'un ``EditorModel`` homogène.

    ``density_kg_m3`` est la masse volumique en kg/m³. Le résultat est un
    ``catory.ModalResult`` ; le modèle d'entrée reste strictement inchangé.
    """
    _validate_analysis_model(model, _MODAL_LABEL)
    density = _positive_number(density_kg_m3, "density_kg_m3")
    modes = _mode_count(n_modes)
    if (not isinstance(mass_formulation, str)
            or mass_formulation not in ("consistent", "lumped")):
        raise ModelError(
            "mass_formulation doit être 'consistent' ou 'lumped' "
            f"({type(mass_formulation).__name__})")
    index = _node_index(model, _MODAL_LABEL)
    mesh = _build_mesh(model, _MODAL_LABEL, index)
    fixed, _ = _fixed_dofs(model, index, _MODAL_LABEL)
    plane_strain = model.hypothesis == "plane_strain"
    try:
        return catory.solve_modal_2d(
            mesh,
            young_Pa=float(model.material.E_Pa),
            poisson=float(model.material.nu),
            density_kg_m3=density,
            thickness_m=float(model.thickness_m),
            plane_strain=plane_strain,
            fixed_dofs=fixed,
            n_modes=modes,
            mass_formulation=mass_formulation,
        )
    except catory.CatoryError as error:
        raise _wrap_catory_error(error, _MODAL_LABEL) from None
    except (OverflowError, ValueError) as error:
        raise ModelError(
            f"{_MODAL_LABEL} : paramètre ou résultat hors plage f64 "
            f"({type(error).__name__})") from None


def _combined_nodal_forces(model, index, fixed_set, label, *,
                           require_free_load=True):
    resolved = getattr(model, "resolved_forces", None)
    if not callable(resolved):
        raise ModelError(f"{label} : charges nodales du modèle indisponibles")
    try:
        items = list(resolved())
    except ModelError:
        raise
    except Exception as error:  # noqa: BLE001
        raise ModelError(
            f"{label} : calcul des charges nodales impossible "
            f"({type(error).__name__})") from None
    totals = {}
    for item in items:
        node_id = getattr(item, "node", None)
        if isinstance(node_id, bool) or not isinstance(node_id, int):
            raise ModelError(f"{label} : nœud de charge invalide")
        position = index.get(node_id)
        if position is None:
            raise ModelError(f"{label} : charge sur un nœud inconnu")
        axis = getattr(item, "axis", None)
        if axis not in ("x", "y"):
            raise ModelError(f"{label} : axe de charge invalide")
        value = _finite_number(
            getattr(item, "value_N", None), f"{label} : charge nodale")
        key = (position, axis)
        totals[key] = totals.get(key, Fraction(0)) + Fraction(value)
    nodal_forces = {}
    for key, exact in totals.items():
        if exact == 0:
            continue
        try:
            number = float(exact)
        except OverflowError:
            raise ModelError(
                f"{label} : somme des charges hors plage f64") from None
        if not math.isfinite(number):
            raise ModelError(f"{label} : somme des charges non finie")
        if number == 0.0 or abs(number) < MIN_NORMAL:
            raise ModelError(f"{label} : somme des charges en sous-flux f64")
        nodal_forces[key] = number
    if require_free_load:
        if not nodal_forces:
            raise ModelError(
                f"{label} : aucun chargement nodal non nul n'est présent")
        has_free = any(
            key not in fixed_set and value != 0.0
            for key, value in nodal_forces.items())
        if not has_free:
            raise ModelError(
                f"{label} : aucune charge nodale non nulle sur un degré de "
                "liberté libre")
    return nodal_forces


def run_buckling_analysis(model, *, n_modes=4):
    """Lance le flambement linéaire 2D T3 d'un ``EditorModel`` homogène.

    Les charges nodales exactes combinées du modèle (forces fixes, pressions
    et forces volumiques via ``resolved_forces()``) alimentent le
    pré-flambement. Le résultat est un ``catory.BucklingResult2D`` et le
    modèle n'est jamais modifié.
    """
    _validate_analysis_model(model, _BUCKLING_LABEL)
    modes = _mode_count(n_modes)
    if getattr(model, "thermal_load", None) is not None:
        raise ModelError(
            f"{_BUCKLING_LABEL} : chargement thermique non supporté")
    index = _node_index(model, _BUCKLING_LABEL)
    mesh = _build_mesh(model, _BUCKLING_LABEL, index)
    fixed, fixed_set = _fixed_dofs(model, index, _BUCKLING_LABEL)
    nodal_forces = _combined_nodal_forces(
        model, index, fixed_set, _BUCKLING_LABEL)
    plane_strain = model.hypothesis == "plane_strain"
    try:
        return catory.solve_buckling_2d(
            mesh,
            young_Pa=float(model.material.E_Pa),
            poisson=float(model.material.nu),
            thickness_m=float(model.thickness_m),
            plane_strain=plane_strain,
            fixed_dofs=fixed,
            nodal_forces=nodal_forces,
            n_modes=modes,
        )
    except catory.CatoryError as error:
        raise _wrap_catory_error(error, _BUCKLING_LABEL) from None
    except (OverflowError, ValueError) as error:
        raise ModelError(
            f"{_BUCKLING_LABEL} : paramètre ou résultat hors plage f64 "
            f"({type(error).__name__})") from None


def run_transient_analysis(model, *, density_kg_m3, dt_s, n_steps,
                           mass_formulation="consistent", rayleigh_alpha=0.0,
                           rayleigh_beta=0.0):
    """Lance l'analyse dynamique transitoire 2D Newmark-β d'un ``EditorModel``.

    Le chargement nodal exact combiné du modèle (forces fixes, pressions et
    forces volumiques via ``resolved_forces()``) est appliqué en échelon
    constant ``f(t) = f_resolved`` avec des appuis homogènes. Le résultat est
    un ``catory.TransientResult2D`` et le modèle reste strictement inchangé.
    """
    _validate_analysis_model(model, _TRANSIENT_LABEL)
    if getattr(model, "thermal_load", None) is not None:
        raise ModelError(
            f"{_TRANSIENT_LABEL} : chargement thermique non supporté")
    density = _positive_number(density_kg_m3, "density_kg_m3")
    dt = _positive_number(dt_s, "dt_s")
    steps = _step_count(n_steps)
    if (not isinstance(mass_formulation, str)
            or mass_formulation not in ("consistent", "lumped")):
        raise ModelError(
            "mass_formulation doit être 'consistent' ou 'lumped' "
            f"({type(mass_formulation).__name__})")
    alpha = _nonnegative_number(rayleigh_alpha, "rayleigh_alpha")
    beta_damp = _nonnegative_number(rayleigh_beta, "rayleigh_beta")
    index = _node_index(model, _TRANSIENT_LABEL)
    mesh = _build_mesh(model, _TRANSIENT_LABEL, index)
    fixed, fixed_set = _fixed_dofs(model, index, _TRANSIENT_LABEL)
    nodal_forces = _combined_nodal_forces(
        model, index, fixed_set, _TRANSIENT_LABEL, require_free_load=False)
    plane_strain = model.hypothesis == "plane_strain"
    try:
        return catory.solve_transient_2d(
            mesh,
            young_Pa=float(model.material.E_Pa),
            poisson=float(model.material.nu),
            density_kg_m3=density,
            thickness_m=float(model.thickness_m),
            plane_strain=plane_strain,
            fixed_dofs=fixed,
            dt_s=dt,
            n_steps=steps,
            nodal_forces=nodal_forces,
            mass_formulation=mass_formulation,
            rayleigh_alpha=alpha,
            rayleigh_beta=beta_damp,
        )
    except catory.CatoryError as error:
        raise _wrap_catory_error(error, _TRANSIENT_LABEL) from None
    except (OverflowError, ValueError) as error:
        raise ModelError(
            f"{_TRANSIENT_LABEL} : paramètre ou résultat hors plage f64 "
            f"({type(error).__name__})") from None
