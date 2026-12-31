"""Analyse modale 2D, flambement linéaire 2D, dynamique transitoire,
analyse harmonique FRF et post-traitement des contraintes opt-in.

Le module est strictement en lecture seule : il valide un ``EditorModel``,
le convertit vers l'API ``catory.Mesh`` / ``solve_modal_2d`` /
``solve_buckling_2d`` / ``solve_transient_2d`` / ``solve_harmonic_2d`` sans
modifier le modèle, et renvoie directement les objets de résultat de
``catory``. Le post-traitement des contraintes s'appuie sur ``catory.stress``
et accepte aussi l'hypothèse axisymétrique. Les appuis non homogènes, les
matériaux hétérogènes, l'axisymétrique pour les analyses dynamiques et les
chargements thermiques non supportés sont refusés explicitement avant tout
appel au solveur.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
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
_HARMONIC_LABEL = "analyse harmonique 2D"
_STRESS_LABEL = "post-traitement des contraintes"
_MAX_HARMONIC_FREQUENCIES = 500
_DENSE_HARMONIC_DOF_LIMIT = 120
_MISSING = object()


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


def _refuse_quads(model, label):
    if getattr(model, "quads", None):
        raise ModelError(
            f"{label} : maillage Q4 non supporté (triangles T3 seuls)")


def _validate_analysis_model(model, label):
    validate = getattr(model, "validate", None)
    if not callable(validate):
        raise ModelError(f"{label} : modèle EditorModel attendu")
    _refuse_quads(model, label)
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


def _harmonic_frequencies(frequencies_Hz, label):
    """Valide une liste ordonnée de 1 à 500 fréquences réelles finies >= 0."""
    if isinstance(frequencies_Hz, (str, bytes, bytearray)):
        raise ModelError(
            f"{label} : frequencies_Hz doit être une liste de fréquences")
    try:
        raw = list(frequencies_Hz)
    except TypeError:
        raise ModelError(
            f"{label} : frequencies_Hz doit être une liste de fréquences"
        ) from None
    if not raw:
        raise ModelError(
            f"{label} : frequencies_Hz ne peut pas être vide")
    if len(raw) > _MAX_HARMONIC_FREQUENCIES:
        raise ModelError(
            f"{label} : frequencies_Hz dépasse la limite de "
            f"{_MAX_HARMONIC_FREQUENCIES} fréquences")
    parsed = []
    for value in raw:
        frequency = _nonnegative_number(value, "frequencies_Hz")
        omega = 2.0 * math.pi * frequency
        if not math.isfinite(omega):
            raise ModelError(
                f"{label} : fréquence hors plage angulaire finie")
        try:
            omega2 = omega * omega
        except OverflowError:
            omega2 = math.inf
        if not math.isfinite(omega2):
            raise ModelError(
                f"{label} : fréquence hors plage dynamique finie")
        parsed.append(frequency)
    return parsed


def run_harmonic_analysis(model, *, frequencies_Hz, density_kg_m3,
                          rayleigh_alpha=0.0, rayleigh_beta=0.0,
                          structural_damping=0.0,
                          mass_formulation="consistent"):
    """Lance l'analyse harmonique FRF 2D T3 d'un ``EditorModel`` homogène.

    Le chargement nodal réel exact combiné du modèle (forces fixes, pressions
    et forces volumiques via ``resolved_forces()``) est appliqué à chaque
    fréquence de ``frequencies_Hz``. Les amortissements de Rayleigh
    (``alpha``, ``beta``) et structural (``eta``) sont finis et positifs ou
    nuls. Le résultat est un ``catory.HarmonicResult`` et le modèle reste
    strictement inchangé.
    """
    _validate_analysis_model(model, _HARMONIC_LABEL)
    if getattr(model, "thermal_load", None) is not None:
        raise ModelError(
            f"{_HARMONIC_LABEL} : chargement thermique non supporté")
    density = _positive_number(density_kg_m3, "density_kg_m3")
    if (not isinstance(mass_formulation, str)
            or mass_formulation not in ("consistent", "lumped")):
        raise ModelError(
            "mass_formulation doit être 'consistent' ou 'lumped' "
            f"({type(mass_formulation).__name__})")
    alpha = _nonnegative_number(rayleigh_alpha, "rayleigh_alpha")
    beta_damp = _nonnegative_number(rayleigh_beta, "rayleigh_beta")
    eta = _nonnegative_number(structural_damping, "structural_damping")
    frequencies = _harmonic_frequencies(frequencies_Hz, _HARMONIC_LABEL)
    index = _node_index(model, _HARMONIC_LABEL)
    mesh = _build_mesh(model, _HARMONIC_LABEL, index)
    fixed, fixed_set = _fixed_dofs(model, index, _HARMONIC_LABEL)
    n_free = 2 * len(model.nodes) - len(fixed)
    if n_free < 1:
        raise ModelError(
            f"{_HARMONIC_LABEL} : au moins un degré de liberté libre "
            "est requis")
    if n_free > _DENSE_HARMONIC_DOF_LIMIT:
        raise ModelError(
            f"{_HARMONIC_LABEL} : {n_free} DDL libres dépassent la limite "
            f"dense de {_DENSE_HARMONIC_DOF_LIMIT} DDL")
    nodal_forces = _combined_nodal_forces(
        model, index, fixed_set, _HARMONIC_LABEL, require_free_load=False)
    plane_strain = model.hypothesis == "plane_strain"
    try:
        return catory.solve_harmonic_2d(
            mesh,
            young_Pa=float(model.material.E_Pa),
            poisson=float(model.material.nu),
            density_kg_m3=density,
            thickness_m=float(model.thickness_m),
            plane_strain=plane_strain,
            fixed_dofs=fixed,
            nodal_forces_real=nodal_forces,
            frequencies_Hz=frequencies,
            mass_formulation=mass_formulation,
            rayleigh_alpha=alpha,
            rayleigh_beta=beta_damp,
            structural_damping=eta,
        )
    except catory.CatoryError as error:
        raise _wrap_catory_error(error, _HARMONIC_LABEL) from None
    except (OverflowError, ValueError) as error:
        raise ModelError(
            f"{_HARMONIC_LABEL} : paramètre ou résultat hors plage f64 "
            f"({type(error).__name__})") from None


# ------------------------------------------------------- contraintes


@dataclass(frozen=True)
class ElementStress:
    """Contraintes principales et invariants d'un triangle T3, en Pa."""

    element_id: int
    element_index: int
    sigma1_Pa: float
    sigma2_Pa: float
    sigma3_Pa: float
    von_mises_Pa: float
    tresca_Pa: float
    hydrostatic_Pa: float
    max_in_plane_shear_Pa: float
    angle_deg: float
    principal_in_plane: tuple
    sxx_Pa: float | None = None
    syy_Pa: float | None = None
    sxy_Pa: float | None = None
    srr_Pa: float | None = None
    szz_Pa: float | None = None
    stt_Pa: float | None = None
    srz_Pa: float | None = None

    def to_dict(self):
        data = {
            "element_id": self.element_id,
            "element_index": self.element_index,
            "sigma1_Pa": self.sigma1_Pa,
            "sigma2_Pa": self.sigma2_Pa,
            "sigma3_Pa": self.sigma3_Pa,
            "von_mises_Pa": self.von_mises_Pa,
            "tresca_Pa": self.tresca_Pa,
            "hydrostatic_Pa": self.hydrostatic_Pa,
            "max_in_plane_shear_Pa": self.max_in_plane_shear_Pa,
            "angle_deg": self.angle_deg,
            "principal_in_plane_Pa": list(self.principal_in_plane),
        }
        for name in ("sxx_Pa", "syy_Pa", "sxy_Pa", "srr_Pa", "szz_Pa",
                     "stt_Pa", "srz_Pa"):
            value = getattr(self, name)
            if value is not None:
                data[name] = value
        return data


@dataclass(frozen=True)
class NodalStress:
    """Moyenne nodale pondérée par aire des composantes de contrainte."""

    node_id: int
    sxx_Pa: float | None = None
    syy_Pa: float | None = None
    sxy_Pa: float | None = None
    srr_Pa: float | None = None
    szz_Pa: float | None = None
    stt_Pa: float | None = None
    srz_Pa: float | None = None

    def to_dict(self):
        data = {"node_id": self.node_id}
        for name in ("sxx_Pa", "syy_Pa", "sxy_Pa", "srr_Pa", "szz_Pa",
                     "stt_Pa", "srz_Pa"):
            value = getattr(self, name)
            if value is not None:
                data[name] = value
        return data


@dataclass(frozen=True)
class EditorStressReport:
    """Rapport de post-traitement des contraintes d'un ``EditorModel``."""

    hypothesis: str
    n_nodes: int
    n_elements: int
    elements: tuple
    nodal_average: tuple
    max_von_mises_Pa: float
    max_tresca_Pa: float
    max_principal_Pa: float
    min_principal_Pa: float
    critical_element_id: int
    critical_element_index: int

    def to_dict(self):
        """Dictionnaire strictement JSON-sérialisable (sans NaN ni infini)."""
        return {
            "hypothesis": self.hypothesis,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "elements": [item.to_dict() for item in self.elements],
            "nodal_average": [
                item.to_dict() for item in self.nodal_average],
            "max_von_mises_Pa": self.max_von_mises_Pa,
            "max_tresca_Pa": self.max_tresca_Pa,
            "max_principal_Pa": self.max_principal_Pa,
            "min_principal_Pa": self.min_principal_Pa,
            "critical_element_id": self.critical_element_id,
            "critical_element_index": self.critical_element_index,
            "max_von_mises_element_id": self.critical_element_id,
        }


def _stress_number(value, label):
    """Valide une contrainte finie sans jamais formater la valeur fautive."""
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


def _sequence_result(value, count, label):
    if not isinstance(value, (list, tuple)):
        raise ModelError(f"{label} doit être une liste")
    if len(value) != count:
        raise ModelError(
            f"{label} : {len(value)} valeur(s) au lieu de {count}")
    return value


def _validate_stress_model(model, label):
    validate = getattr(model, "validate", None)
    if not callable(validate):
        raise ModelError(f"{label} : modèle EditorModel attendu")
    _refuse_quads(model, label)
    validate()
    hypothesis = getattr(model, "hypothesis", None)
    if hypothesis not in (
            "plane_stress", "plane_strain", "axisymmetric"):
        raise ModelError(
            f"{label} : hypothèse non supportée "
            f"({type(hypothesis).__name__})")
    if not isinstance(getattr(model, "nodes", None), (list, tuple)):
        raise ModelError(f"{label} : liste de nœuds absente")
    if not isinstance(getattr(model, "triangles", None), (list, tuple)):
        raise ModelError(f"{label} : liste de triangles absente")
    return hypothesis


def _required_field(mapping, key, label):
    if key not in mapping:
        raise ModelError(f"{label} : composante {key} absente")
    return _stress_number(mapping[key], f"{label} : {key}")


def _extract_element_components(model, result, hypothesis, label):
    """Extrait les composantes par élément depuis un résultat statique."""
    count = len(model.triangles)
    if result is None:
        raise ModelError(f"{label} : aucun résultat statique fourni")

    if isinstance(result, Mapping):
        result_hypothesis = result.get("hypothesis")
        if result_hypothesis is not None:
            if result_hypothesis != hypothesis:
                raise ModelError(
                    f"{label} : hypothèse du résultat incompatible avec "
                    "le modèle")
        if "elements" in result:
            rows = _sequence_result(
                result["elements"], count, f"{label} : elements")
            id_to_pos = {}
            for pos, triangle in enumerate(model.triangles):
                tid = getattr(triangle, "id", None)
                if not isinstance(tid, bool) and isinstance(tid, int):
                    id_to_pos[tid] = pos
            has_ids = [
                isinstance(row, Mapping) and (
                    "element_id" in row or "id" in row)
                for row in rows
            ]
            use_ids = any(has_ids)
            if use_ids and not all(has_ids):
                raise ModelError(
                    f"{label} : element_id doit être fourni sur tous les "
                    "éléments ou sur aucun")
            components = [None] * count
            seen_ids = set()
            for index, row in enumerate(rows):
                row_label = f"{label} : élément {index + 1}"
                if not isinstance(row, Mapping):
                    raise ModelError(
                        f"{row_label} : dictionnaire de composantes attendu")
                if use_ids:
                    raw_eid = (row["element_id"]
                               if "element_id" in row else row["id"])
                    if isinstance(raw_eid, bool) or not isinstance(
                            raw_eid, int):
                        raise ModelError(
                            f"{row_label} : element_id doit être un entier "
                            f"({type(raw_eid).__name__})")
                    if raw_eid not in id_to_pos:
                        raise ModelError(
                            f"{row_label} : element_id inconnu dans le modèle")
                    if raw_eid in seen_ids:
                        raise ModelError(
                            f"{row_label} : element_id dupliqué")
                    seen_ids.add(raw_eid)
                    target_pos = id_to_pos[raw_eid]
                else:
                    target_pos = index
                if hypothesis == "axisymmetric":
                    srr = _required_field(row, "srr_Pa", row_label)
                    szz = _required_field(row, "szz_Pa", row_label)
                    stt = _required_field(row, "stt_Pa", row_label)
                    srz = _required_field(row, "srz_Pa", row_label)
                    components[target_pos] = {
                        "srr_Pa": srr, "szz_Pa": szz,
                        "stt_Pa": stt, "srz_Pa": srz,
                    }
                else:
                    sxx = _required_field(row, "sxx_Pa", row_label)
                    syy = _required_field(row, "syy_Pa", row_label)
                    sxy = _required_field(row, "sxy_Pa", row_label)
                    if hypothesis == "plane_strain":
                        if "szz_Pa" not in row or row["szz_Pa"] is None:
                            raise ModelError(
                                f"{row_label} : résultat plane_strain "
                                "incomplet (szz_Pa absent)")
                        szz = _stress_number(
                            row["szz_Pa"], f"{row_label} : szz_Pa")
                    else:
                        szz = 0.0
                        if "szz_Pa" in row and row["szz_Pa"] is not None:
                            szz = _stress_number(
                                row["szz_Pa"], f"{row_label} : szz_Pa")
                    components[target_pos] = {
                        "sxx_Pa": sxx, "syy_Pa": syy,
                        "sxy_Pa": sxy, "szz_Pa": szz,
                    }
            return components

        raw_rows = result.get("stresses")
        if raw_rows is None:
            raw_rows = result.get("stress")
        if raw_rows is None:
            raise ModelError(
                f"{label} : résultat incomplet (elements ou stresses absent)")
        rows = _sequence_result(
            raw_rows, count, f"{label} : stresses")
        triples = []
        for index, row in enumerate(rows):
            row_label = f"{label} : contraintes de l'élément {index + 1}"
            values = _sequence_result(row, 3, row_label)
            triples.append(tuple(
                _stress_number(value, f"{row_label}[{component}]")
                for component, value in enumerate(values)))
        if hypothesis == "axisymmetric":
            raw_tt = result.get("stress_tt")
            if raw_tt is None:
                raw_tt = result.get("stress_theta")
            if raw_tt is None:
                raw_tt = result.get("s_theta")
            if raw_tt is None:
                raise ModelError(
                    f"{label} : résultat axisymétrique : contrainte "
                    "circonférentielle stress_tt absente")
            tt = _sequence_result(
                raw_tt, count, f"{label} : stress_tt")
            raw_zz = result.get("stress_zz")
            if raw_zz is not None:
                if not isinstance(raw_zz, (list, tuple)) or len(raw_zz):
                    raise ModelError(
                        f"{label} : contrainte szz hors plan interdite en "
                        "axisymétrique")
            return [{
                "srr_Pa": sxx, "szz_Pa": syy, "stt_Pa": _stress_number(
                    tt[index], f"{label} : stress_tt[{index}]"),
                "srz_Pa": sxy,
            } for index, (sxx, syy, sxy) in enumerate(triples)]
        raw_zz = result.get("stress_zz")
        if raw_zz is None:
            if hypothesis == "plane_strain":
                raise ModelError(
                    f"{label} : résultat plane_strain incomplet "
                    "(stress_zz absent)")
            zz = [0.0] * count
        else:
            zz_rows = _sequence_result(
                raw_zz, count, f"{label} : stress_zz")
            zz = [_stress_number(value, f"{label} : stress_zz[{index}]")
                  for index, value in enumerate(zz_rows)]
        return [{
            "sxx_Pa": sxx, "syy_Pa": syy, "sxy_Pa": sxy,
            "szz_Pa": zz[index],
        } for index, (sxx, syy, sxy) in enumerate(triples)]

    result_hypothesis = getattr(result, "hypothesis", None)
    if result_hypothesis is not None:
        if result_hypothesis != hypothesis:
            raise ModelError(
                f"{label} : hypothèse du résultat incompatible avec le "
                "modèle")
    raw_rows = getattr(result, "stress", _MISSING)
    if raw_rows is _MISSING:
        raw_rows = getattr(result, "stresses", _MISSING)
    if raw_rows is _MISSING:
        raise ModelError(f"{label} : résultat incomplet (stress absent)")
    rows = _sequence_result(raw_rows, count, f"{label} : stress")
    triples = []
    for index, row in enumerate(rows):
        row_label = f"{label} : contraintes de l'élément {index + 1}"
        values = _sequence_result(row, 3, row_label)
        triples.append(tuple(
            _stress_number(value, f"{row_label}[{component}]")
            for component, value in enumerate(values)))
    if hypothesis == "axisymmetric":
        raw_tt = getattr(result, "stress_tt", _MISSING)
        if raw_tt is _MISSING:
            raw_tt = getattr(result, "stress_theta", _MISSING)
        if raw_tt is _MISSING:
            raw_tt = getattr(result, "s_theta", _MISSING)
        if raw_tt is _MISSING or raw_tt is None:
            raise ModelError(
                f"{label} : résultat axisymétrique : contrainte "
                "circonférentielle stress_tt absente")
        tt = _sequence_result(
            raw_tt, count, f"{label} : stress_tt")
        raw_zz = getattr(result, "stress_zz", None)
        if raw_zz is not None and (
                not isinstance(raw_zz, (list, tuple)) or len(raw_zz)):
            raise ModelError(
                f"{label} : contrainte szz hors plan interdite en "
                "axisymétrique")
        return [{
            "srr_Pa": sxx, "szz_Pa": syy,
            "stt_Pa": _stress_number(tt[index], f"{label} : stress_tt"),
            "srz_Pa": sxy,
        } for index, (sxx, syy, sxy) in enumerate(triples)]
    raw_zz = getattr(result, "stress_zz", None)
    if raw_zz is None:
        if hypothesis == "plane_strain":
            raise ModelError(
                f"{label} : résultat plane_strain incomplet "
                "(stress_zz absent)")
        zz = [0.0] * count
    else:
        zz_rows = _sequence_result(
            raw_zz, count, f"{label} : stress_zz")
        zz = [_stress_number(value, f"{label} : stress_zz[{index}]")
              for index, value in enumerate(zz_rows)]
    return [{
        "sxx_Pa": sxx, "syy_Pa": syy, "sxy_Pa": sxy,
        "szz_Pa": zz[index],
    } for index, (sxx, syy, sxy) in enumerate(triples)]


def _nodal_stress_average(model, mesh, components, hypothesis, label):
    """Moyenne pondérée par aire des contraintes, node.id préservés."""
    points = mesh.points
    cells = mesh.cells
    areas = []
    for corners in cells:
        (x1, y1), (x2, y2), (x3, y3) = (
            points[corners[0]], points[corners[1]], points[corners[2]])
        cross = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = abs(cross)
        if not math.isfinite(area) or area <= 0.0:
            raise ModelError(
                f"{label} : aire non finie ou nulle pour la moyenne nodale")
        areas.append(area)
    max_area = max(areas)
    weights = [area / max_area for area in areas]
    contributions = [[] for _ in model.nodes]
    for element_index, corners in enumerate(cells):
        weight = weights[element_index]
        for position in corners:
            contributions[position].append((element_index, weight))
    if hypothesis == "axisymmetric":
        field_names = ("srr_Pa", "szz_Pa", "stt_Pa", "srz_Pa")
    else:
        field_names = ("sxx_Pa", "syy_Pa", "sxy_Pa", "szz_Pa")
    arrays = {
        name: [component[name] for component in components]
        for name in field_names
    }
    averages = []
    for position, pairs in enumerate(contributions):
        total_weight = math.fsum(weight for _, weight in pairs)
        if not math.isfinite(total_weight) or total_weight <= 0.0:
            raise ModelError(
                f"{label} : nœud sans contribution valide pour la moyenne")
        values = {}
        for name in field_names:
            column = arrays[name]
            local_scale = max(
                abs(column[element_index]) for element_index, _ in pairs)
            if local_scale == 0.0:
                values[name] = 0.0
                continue
            mean_normalized = math.fsum(
                weight * (column[element_index] / local_scale)
                for element_index, weight in pairs) / total_weight
            value = mean_normalized * local_scale
            if not math.isfinite(value):
                raise ModelError(
                    f"{label} : moyenne nodale hors plage f64")
            values[name] = 0.0 if value == 0.0 else value
        node = model.nodes[position]
        averages.append(NodalStress(node_id=node.id, **values)
                        if hypothesis != "axisymmetric" else
                        NodalStress(node_id=node.id, srr_Pa=values["srr_Pa"],
                                    szz_Pa=values["szz_Pa"],
                                    stt_Pa=values["stt_Pa"],
                                    srz_Pa=values["srz_Pa"]))
    return tuple(averages)


def _max_in_plane_shear(sa, sb, sab, label):
    from fractions import Fraction

    half_diff = float((Fraction(sa) - Fraction(sb)) / 2)
    tau_max = math.hypot(half_diff, sab)
    if not math.isfinite(tau_max):
        raise ModelError(
            f"{label} : cisaillement maximal hors plage f64")
    return tau_max


def run_stress_analysis(model, result):
    """Post-traite les contraintes principales d'un résultat statique.

    Accepte un résultat statique ``ui/editor`` (objet issu de
    ``parse_result`` / ``solve.validate_result``, ou dictionnaire validé
    contenant ``elements`` ou ``stresses``) et calcule pour chaque triangle
    les contraintes principales via ``catory.principal_stresses_2d`` ou
    ``catory.principal_stresses_3d`` (axisymétrique), la moyenne nodale
    pondérée par aire et les extrema globaux. Le modèle et le résultat ne
    sont jamais modifiés.
    """
    label = _STRESS_LABEL
    hypothesis = _validate_stress_model(model, label)
    index = _node_index(model, label)
    mesh = _build_mesh(model, label, index)
    components = _extract_element_components(
        model, result, hypothesis, label)
    elements = []
    try:
        for position, (triangle, component) in enumerate(
                zip(model.triangles, components)):
            element_id = getattr(triangle, "id", None)
            if isinstance(element_id, bool) or not isinstance(
                    element_id, int):
                raise ModelError(
                    f"{label} : identifiant de triangle invalide "
                    f"({type(element_id).__name__})")
            if hypothesis == "axisymmetric":
                srr = component["srr_Pa"]
                szz = component["szz_Pa"]
                stt = component["stt_Pa"]
                srz = component["srz_Pa"]
                state = catory.principal_stresses_3d(
                    srr, szz, stt, srz, 0.0, 0.0)
                plane = catory.principal_stresses_2d(srr, szz, srz)
                in_plane = plane.principal_in_plane
                tau_max = _max_in_plane_shear(srr, szz, srz, label)
                item = ElementStress(
                    element_id=element_id,
                    element_index=position,
                    sigma1_Pa=state.sigma_1_Pa,
                    sigma2_Pa=state.sigma_2_Pa,
                    sigma3_Pa=state.sigma_3_Pa,
                    von_mises_Pa=state.von_mises_Pa,
                    tresca_Pa=state.tresca_Pa,
                    hydrostatic_Pa=state.hydrostatic_Pa,
                    max_in_plane_shear_Pa=tau_max,
                    angle_deg=math.degrees(plane.angle_rad),
                    principal_in_plane=(in_plane[0], in_plane[1]),
                    srr_Pa=srr, szz_Pa=szz, stt_Pa=stt, srz_Pa=srz,
                )
            else:
                sxx = component["sxx_Pa"]
                syy = component["syy_Pa"]
                sxy = component["sxy_Pa"]
                szz = component["szz_Pa"]
                state = catory.principal_stresses_2d(
                    sxx, syy, sxy, szz=szz)
                in_plane = state.principal_in_plane
                tau_max = _max_in_plane_shear(sxx, syy, sxy, label)
                item = ElementStress(
                    element_id=element_id,
                    element_index=position,
                    sigma1_Pa=state.sigma_1_Pa,
                    sigma2_Pa=state.sigma_2_Pa,
                    sigma3_Pa=state.sigma_3_Pa,
                    von_mises_Pa=state.von_mises_Pa,
                    tresca_Pa=state.tresca_Pa,
                    hydrostatic_Pa=state.hydrostatic_Pa,
                    max_in_plane_shear_Pa=tau_max,
                    angle_deg=math.degrees(state.angle_rad),
                    principal_in_plane=(in_plane[0], in_plane[1]),
                    sxx_Pa=sxx, syy_Pa=syy, sxy_Pa=sxy, szz_Pa=szz,
                )
            elements.append(item)
    except catory.CatoryError as error:
        raise _wrap_catory_error(error, label) from None
    except (OverflowError, ValueError) as error:
        raise ModelError(
            f"{label} : paramètre ou résultat hors plage f64 "
            f"({type(error).__name__})") from None
    if not elements:
        raise ModelError(f"{label} : le modèle ne contient aucun triangle")
    nodal_average = _nodal_stress_average(
        model, mesh, components, hypothesis, label)
    max_von_mises = max(item.von_mises_Pa for item in elements)
    max_tresca = max(item.tresca_Pa for item in elements)
    max_principal = max(item.sigma1_Pa for item in elements)
    min_principal = min(item.sigma3_Pa for item in elements)
    critical = max(elements, key=lambda item: item.von_mises_Pa)
    return EditorStressReport(
        hypothesis=hypothesis,
        n_nodes=len(model.nodes),
        n_elements=len(model.triangles),
        elements=tuple(elements),
        nodal_average=nodal_average,
        max_von_mises_Pa=max_von_mises,
        max_tresca_Pa=max_tresca,
        max_principal_Pa=max_principal,
        min_principal_Pa=min_principal,
        critical_element_id=critical.element_id,
        critical_element_index=critical.element_index,
    )
