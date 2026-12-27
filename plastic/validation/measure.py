#!/usr/bin/env python3
"""Étude reproductible du point matériel plastique uniaxial.

Le moteur réel est le binaire Blood ``plastic`` appelé via l'API Python
``catory.PlasticMaterial.history``. Les références sont fermées et
indépendantes : arithmétique rationnelle exacte (``fractions.Fraction``),
intégration analytique du travail par segments découpés aux seuils exacts.
Aucun second moteur n'est utilisé.

    make -C plastic plastic
    python3 -I plastic/validation/measure.py \
        --json plastic/validation/results.json
"""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(REPOSITORY / "python"))

import catory  # noqa: E402

POINT_SOURCE_PATTERNS = ("plastic/workspace.blood", "plastic/src/*.blood")

COMMANDS = (
    "make -C plastic plastic",
    "python3 -I plastic/validation/measure.py --json plastic/validation/results.json",
    "python3 -m unittest discover -s plastic/validation -v",
)

ERROR_METRICS = (
    "strain_target_error_scaled",
    "strain_increment_error_scaled",
    "stress_error_scaled",
    "plastic_strain_error_scaled",
    "accumulated_plastic_strain_error_scaled",
    "current_yield_error_scaled",
    "tangent_error_scaled",
    "dissipation_increment_error_scaled",
    "cumulative_dissipation_error_scaled",
    "stored_energy_error_scaled",
    "work_incremental_error_scaled",
    "work_cumulative_error_scaled",
)

ERROR_THRESHOLD_KEYS = (
    "stress_error_scaled",
    "tangent_error_scaled",
    "strain_target_error_scaled",
    "strain_increment_error_scaled",
    "plastic_strain_error_scaled",
    "accumulated_plastic_strain_error_scaled",
    "current_yield_error_scaled",
    "dissipation_increment_error_scaled",
    "cumulative_dissipation_error_scaled",
    "stored_energy_error_scaled",
    "work_incremental_error_scaled",
    "work_cumulative_error_scaled",
)

SUMMARY_THRESHOLD_KEYS = {
    "max_strain_target_error_scaled": "strain_target_error_scaled",
    "max_strain_increment_error_scaled": "strain_increment_error_scaled",
    "max_stress_error_scaled": "stress_error_scaled",
    "max_plastic_strain_error_scaled": "plastic_strain_error_scaled",
    "max_accumulated_plastic_strain_error_scaled":
        "accumulated_plastic_strain_error_scaled",
    "max_current_yield_error_scaled": "current_yield_error_scaled",
    "max_tangent_error_scaled": "tangent_error_scaled",
    "max_dissipation_increment_error_scaled":
        "dissipation_increment_error_scaled",
    "max_cumulative_dissipation_error_scaled":
        "cumulative_dissipation_error_scaled",
    "max_stored_energy_error_scaled": "stored_energy_error_scaled",
    "max_work_incremental_error_scaled": "work_incremental_error_scaled",
    "max_work_cumulative_error_scaled": "work_cumulative_error_scaled",
    "max_subdivision_stress_gap_scaled": "subdivision_stress_gap_scaled",
    "max_subdivision_tangent_gap_scaled": "subdivision_tangent_gap_scaled",
    "max_subdivision_state_gap_scaled": "subdivision_state_gap_scaled",
    "max_subdivision_energy_gap_scaled": "subdivision_energy_gap_scaled",
}


def _fraction(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("booléen refusé dans une référence rationnelle")
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(str(value))


def _subdivide(strains, parts=2):
    result = [strains[0]]
    for start, end in zip(strains, strains[1:]):
        for index in range(1, parts + 1):
            result.append(start + (end - start) * Fraction(index, parts))
    return tuple(result)


def build_cases():
    """Définition déterministe des cas, entièrement en fractions exactes."""
    cycle_young = _fraction(200_000_000_000)
    cycle_yield = _fraction(200_000_000)
    cycle_hardening = _fraction(20_000_000_000)
    cycle_strains = tuple(Fraction(unit, 10000)
                          for unit in (0, 10, 32, 20, 8, -14, 0))
    coarse_strains = tuple(Fraction(unit, 10000)
                           for unit in (0, 32, 20, -14, 0))
    plateau_young = _fraction(210_000_000_000)
    plateau_yield = _fraction(250_000_000)
    plateau_hardening = _fraction(2_000_000_000)
    inversion_young = _fraction(200_000_000_000)
    inversion_yield = _fraction(200_000_000)
    inversion_strains = (_fraction("0.002"), _fraction(0),
                         _fraction("-0.002"), _fraction(0))
    subdivided = _subdivide(cycle_strains)
    return (
        {
            "name": "cycle_sept_pas",
            "description": "Cycle analytique à sept pas, écrouissage positif, "
                           "passages par les seuils dans les deux sens.",
            "young": cycle_young,
            "yield": cycle_yield,
            "hardening": cycle_hardening,
            "strains": cycle_strains,
        },
        {
            "name": "trajet_grossier",
            "description": "Mêmes extrémités que le cycle à sept pas en "
                           "sautant les seuils ; le travail est découpé aux "
                           "seuils exacts à l'intérieur des branches.",
            "young": cycle_young,
            "yield": cycle_yield,
            "hardening": cycle_hardening,
            "strains": coarse_strains,
        },
        {
            "name": "palier_00317",
            "description": "Palier répété à 0,00317, au voisinage d'arrondi "
                           "de la surface de charge (E = 210 GPa, Y = 250 MPa, "
                           "H = 2 GPa).",
            "young": plateau_young,
            "yield": plateau_yield,
            "hardening": plateau_hardening,
            "strains": (_fraction("0.00317"), _fraction("0.00317")),
            "repeated_steps": (1, 2),
        },
        {
            "name": "palier_00121",
            "description": "Palier répété à 0,00121, au voisinage d'arrondi "
                           "de la surface de charge (E = 210 GPa, Y = 250 MPa, "
                           "H = 2 GPa).",
            "young": plateau_young,
            "yield": plateau_yield,
            "hardening": plateau_hardening,
            "strains": (_fraction("0.00121"), _fraction("0.00121")),
            "repeated_steps": (1, 2),
        },
        {
            "name": "palier_parfait",
            "description": "Écrouissage nul (H = 0), palier plastique à "
                           "contrainte constante puis pas répété sans évolution.",
            "young": cycle_young,
            "yield": cycle_yield,
            "hardening": _fraction(0),
            "strains": (_fraction("0.002"), _fraction("0.003"),
                        _fraction("0.003")),
            "repeated_steps": (2, 3),
        },
        {
            "name": "inversion_ecrouissage_positif",
            "description": "Inversion symétrique avec écrouissage linéaire "
                           "positif (H = 20 GPa).",
            "young": inversion_young,
            "yield": inversion_yield,
            "hardening": cycle_hardening,
            "strains": inversion_strains,
        },
        {
            "name": "inversion_ecrouissage_nul",
            "description": "Même trajet d'inversion avec écrouissage linéaire "
                           "nul (H = 0).",
            "young": inversion_young,
            "yield": inversion_yield,
            "hardening": _fraction(0),
            "strains": inversion_strains,
        },
        {
            "name": "subdivision_branches",
            "description": "Chaque branche du cycle à sept pas est subdivisée "
                           "en deux sous-pas ; les sommets doivent retrouver "
                           "le cycle.",
            "young": cycle_young,
            "yield": cycle_yield,
            "hardening": cycle_hardening,
            "strains": subdivided,
            "subdivision": {
                "source_case": "cycle_sept_pas",
                "vertex_indices": tuple(range(0, len(subdivided), 2)),
                "source_vertex_indices": tuple(range(len(cycle_strains))),
            },
        },
    )


def stress_on_branch(strain, young, yield_old, plastic_old, tangent,
                     threshold_tension, threshold_compression):
    """Contrainte continue le long d'une branche monotone de déformation."""
    if strain > threshold_tension:
        return yield_old + tangent * (strain - threshold_tension)
    if strain < threshold_compression:
        return -yield_old + tangent * (strain - threshold_compression)
    return young * (strain - plastic_old)


def integrate_branch_work(young, yield0, hardening, plastic_old, alpha_old,
                          strain_old, strain_new):
    """Intègre exactement sigma d(epsilon) par segments aux seuils exacts.

    La contrainte est affine sur chaque segment entre deux seuils ou une
    extrémité : la règle du trapèze y est exacte. Les fractions restent
    exactes jusqu'à la sérialisation.
    """
    if strain_new == strain_old:
        return (Fraction(0), [], [], {
            "tension": plastic_old + (yield0 + hardening * alpha_old) / young,
            "compression": plastic_old - (yield0 + hardening * alpha_old) / young,
        })
    yield_old = yield0 + hardening * alpha_old
    threshold_tension = plastic_old + yield_old / young
    threshold_compression = plastic_old - yield_old / young
    tangent = (young * hardening / (young + hardening)
               if hardening != 0 else Fraction(0))
    low, high = sorted((strain_old, strain_new))
    internal = [threshold for threshold in
                (threshold_tension, threshold_compression)
                if low < threshold < high]
    internal.sort(reverse=strain_new < strain_old)
    points = [strain_old, *internal, strain_new]
    segments = []
    total = Fraction(0)
    for start, end in zip(points, points[1:]):
        stress_start = stress_on_branch(
            start, young, yield_old, plastic_old, tangent,
            threshold_tension, threshold_compression)
        stress_end = stress_on_branch(
            end, young, yield_old, plastic_old, tangent,
            threshold_tension, threshold_compression)
        work = (stress_start + stress_end) * (end - start) / 2
        middle = (start + end) / 2
        if middle > threshold_tension:
            regime = "plastic_positive"
        elif middle < threshold_compression:
            regime = "plastic_negative"
        else:
            regime = "elastic"
        segments.append({
            "strain_start": start,
            "strain_end": end,
            "stress_start_Pa": stress_start,
            "stress_end_Pa": stress_end,
            "work_J_m3": work,
            "regime": regime,
        })
        total += work
    thresholds = {
        "tension": threshold_tension,
        "compression": threshold_compression,
    }
    return total, segments, internal, thresholds


def exact_history(young, yield0, hardening, strains):
    """Retour mapping uniaxial fermé en arithmétique rationnelle exacte."""
    strain_old = Fraction(0)
    plastic_old = Fraction(0)
    alpha_old = Fraction(0)
    dissipation_old = Fraction(0)
    work_old = Fraction(0)
    stored_old = Fraction(0)
    steps = []
    identities_exact = True
    for number, target in enumerate(strains, 1):
        increment = target - strain_old
        trial = young * (target - plastic_old)
        yield_old = yield0 + hardening * alpha_old
        if abs(trial) <= yield_old:
            stress = trial
            current_yield = yield_old
            tangent = young
            step_dissipation = Fraction(0)
            plastic_strain = plastic_old
            alpha = alpha_old
            dissipation = dissipation_old
            is_plastic = False
        else:
            multiplier = (abs(trial) - yield_old) / (young + hardening)
            sign = Fraction(1) if trial > 0 else Fraction(-1)
            plastic_strain = plastic_old + sign * multiplier
            alpha = alpha_old + multiplier
            current_yield = yield0 + hardening * alpha
            stress = sign * current_yield
            tangent = (young * hardening / (young + hardening)
                       if hardening != 0 else Fraction(0))
            step_dissipation = yield0 * multiplier
            dissipation = dissipation_old + step_dissipation
            is_plastic = True
        stored = (stress * stress / (2 * young)
                  + hardening * alpha * alpha / 2)
        work_increment, segments, internal, thresholds = integrate_branch_work(
            young, yield0, hardening, plastic_old, alpha_old,
            strain_old, target)
        work = work_old + work_increment
        identity = (
            work == stored + dissipation
            and work_increment == (stored - stored_old) + step_dissipation
        )
        identities_exact = identities_exact and identity
        steps.append({
            "step": number,
            "strain_target": target,
            "strain_increment": increment,
            "stress_Pa": stress,
            "plastic_strain": plastic_strain,
            "accumulated_plastic_strain": alpha,
            "current_yield_Pa": current_yield,
            "consistent_tangent_Pa": tangent,
            "dissipation_increment_J_m3": step_dissipation,
            "cumulative_dissipation_J_m3": dissipation,
            "stored_energy_J_m3": stored,
            "work_increment_J_m3": work_increment,
            "cumulative_work_J_m3": work,
            "regime": "plastic" if is_plastic else "elastic",
            "yield_thresholds_strain": thresholds,
            "internal_breakpoints_strain": internal,
            "work_segments": segments,
            "work_identity_exact": identity,
        })
        strain_old = target
        plastic_old = plastic_strain
        alpha_old = alpha
        dissipation_old = dissipation
        work_old = work
        stored_old = stored
    return {"steps": steps, "identities_exact": identities_exact}


def json_ready(value):
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def _scales(spec, reference_steps):
    young = float(spec["young"])
    hardening = float(spec["hardening"])
    yield0 = float(spec["yield"])
    stress_scale = max(
        [abs(float(step["stress_Pa"])) for step in reference_steps]
        + [abs(float(step["current_yield_Pa"])) for step in reference_steps]
        + [abs(yield0)])
    strain_scale = max(
        [abs(float(step["strain_target"])) for step in reference_steps]
        + [abs(float(step["plastic_strain"])) for step in reference_steps]
        + [abs(float(step["accumulated_plastic_strain"]))
           for step in reference_steps]
        + [1e-12])
    tangent_scale = max(abs(young), abs(hardening), 1.0)
    energy_scale = max(
        [abs(float(step["stored_energy_J_m3"])) for step in reference_steps]
        + [abs(float(step["cumulative_dissipation_J_m3"]))
           for step in reference_steps]
        + [abs(float(step["cumulative_work_J_m3"]))
           for step in reference_steps]
        + [abs(float(step["work_increment_J_m3"]))
           for step in reference_steps]
        + [1e-12])
    return {
        "stress_Pa": stress_scale,
        "strain": strain_scale,
        "tangent_Pa": tangent_scale,
        "energy_J_m3": energy_scale,
    }


def step_errors(engine, reference, scales, previous_stored):
    values = dict(engine)
    values["work_increment_J_m3"] = (engine["stored_energy_J_m3"] - previous_stored
                                      + engine["dissipation_increment_J_m3"])
    fields = (
        ("strain_target", "strain_target", "strain"),
        ("strain_increment", "strain_increment", "strain"),
        ("stress", "stress_Pa", "stress_Pa"),
        ("plastic_strain", "plastic_strain", "strain"),
        ("accumulated_plastic_strain", "accumulated_plastic_strain", "strain"),
        ("current_yield", "current_yield_Pa", "stress_Pa"),
        ("tangent", "consistent_tangent_Pa", "tangent_Pa"),
        ("dissipation_increment", "dissipation_increment_J_m3", "energy_J_m3"),
        ("cumulative_dissipation", "cumulative_dissipation_J_m3", "energy_J_m3"),
        ("stored_energy", "stored_energy_J_m3", "energy_J_m3"),
        ("work_incremental", "work_increment_J_m3", "energy_J_m3"),
        ("work_cumulative", "cumulative_work_J_m3", "energy_J_m3"),
    )
    return {name + "_error_scaled": abs(values[field] - float(reference[field])) / scales[unit]
            for name, field, unit in fields}


def measure_case(spec, binary):
    material = catory.PlasticMaterial(
        young_pa=float(spec["young"]),
        initial_yield_pa=float(spec["yield"]),
        hardening_pa=float(spec["hardening"]),
    )
    targets = tuple(float(strain) for strain in spec["strains"])
    history = material.history(targets, binary=str(binary))
    reference = exact_history(
        spec["young"], spec["yield"], spec["hardening"], spec["strains"])
    reference_steps = reference["steps"]
    scales = _scales(spec, reference_steps)
    stress_scale = scales["stress_Pa"]
    strain_scale = scales["strain"]
    tangent_scale = scales["tangent_Pa"]
    energy_scale = scales["energy_J_m3"]
    maxima = {key: 0.0 for key in ERROR_METRICS}
    regime_mismatches = 0
    step_records = []
    previous_stored = 0.0
    for step, reference_step in zip(history, reference_steps):
        engine = {
            "strain_target": step.total_strain,
            "strain_increment": step.strain_increment,
            "stress_Pa": step.stress_pa,
            "plastic_strain": step.plastic_strain,
            "accumulated_plastic_strain":
                step.accumulated_plastic_strain,
            "current_yield_Pa": step.current_yield_pa,
            "consistent_tangent_Pa": step.consistent_tangent_pa,
            "dissipation_increment_J_m3":
                step.dissipation_increment_j_m3,
            "cumulative_dissipation_J_m3":
                step.cumulative_dissipation_j_m3,
            "stored_energy_J_m3": step.stored_energy_j_m3,
            "cumulative_work_J_m3": step.stored_energy_j_m3 + step.cumulative_dissipation_j_m3,
            "regime": step.regime,
        }
        errors = step_errors(engine, reference_step, scales, previous_stored)
        for key, value in errors.items():
            maxima[key] = max(maxima[key], value)
        regime_match = step.regime == reference_step["regime"]
        if not regime_match:
            regime_mismatches += 1
        step_records.append({
            "step": step.number,
            "reference": json_ready(reference_step),
            "engine": engine,
            "errors_scaled": errors,
            "regime_match": regime_match,
        })
        previous_stored = step.stored_energy_j_m3
    metrics = dict(maxima)
    metrics["regime_mismatch_count"] = regime_mismatches
    result = {
        "name": spec["name"],
        "description": spec["description"],
        "material": {
            "young_Pa": float(spec["young"]),
            "initial_yield_Pa": float(spec["yield"]),
            "hardening_Pa": float(spec["hardening"]),
        },
        "strains": [float(strain) for strain in spec["strains"]],
        "reference_method": "retour mapping rationnel exact et intégration "
                            "analytique du travail par segments aux seuils",
        "scales": scales,
        "steps": step_records,
        "metrics": metrics,
        "reference_identities_exact": reference["identities_exact"],
    }
    if "repeated_steps" in spec:
        first_number, repeated_number = spec["repeated_steps"]
        first = history[first_number - 1]
        repeated = history[repeated_number - 1]
        result["plateau_check"] = {
            "first_step": first_number,
            "repeated_step": repeated_number,
            "stress_change_scaled": abs(
                repeated.stress_pa - first.stress_pa) / stress_scale,
            "state_change_scaled": max(
                abs(repeated.plastic_strain - first.plastic_strain),
                abs(repeated.accumulated_plastic_strain
                    - first.accumulated_plastic_strain)) / strain_scale,
            "energy_change_scaled": max(
                abs(repeated.stored_energy_j_m3
                    - first.stored_energy_j_m3),
                abs(repeated.cumulative_dissipation_j_m3
                    - first.cumulative_dissipation_j_m3)) / energy_scale,
            "dissipation_increment_J_m3":
                repeated.dissipation_increment_j_m3,
            "regime": repeated.regime,
            "tangent_Pa": repeated.consistent_tangent_pa,
            "expected_tangent_Pa": float(spec["young"]),
            "tangent_error_scaled": abs(
                repeated.consistent_tangent_pa - float(spec["young"]))
                / tangent_scale,
        }
    if "subdivision" in spec:
        subdivision = spec["subdivision"]
        result["subdivision_of"] = subdivision["source_case"]
        result["vertex_steps"] = [
            index + 1 for index in subdivision["vertex_indices"]]
        result["source_vertex_steps"] = [
            index + 1 for index in subdivision["source_vertex_indices"]]
    return result


def add_subdivision_invariance(cases):
    by_name = {case["name"]: case for case in cases}
    for case in cases:
        if "subdivision_of" not in case:
            continue
        source = by_name[case["subdivision_of"]]
        scales = source["scales"]
        stress_gap = 0.0
        tangent_gap = 0.0
        state_gap = 0.0
        energy_gap = 0.0
        for vertex_step, source_step in zip(
                case["vertex_steps"], case["source_vertex_steps"]):
            left = case["steps"][vertex_step - 1]["engine"]
            right = source["steps"][source_step - 1]["engine"]
            stress_gap = max(
                stress_gap,
                abs(left["stress_Pa"] - right["stress_Pa"])
                / scales["stress_Pa"],
                abs(left["current_yield_Pa"] - right["current_yield_Pa"])
                / scales["stress_Pa"])
            tangent_gap = max(
                tangent_gap,
                abs(left["consistent_tangent_Pa"]
                    - right["consistent_tangent_Pa"])
                / scales["tangent_Pa"])
            state_gap = max(
                state_gap,
                abs(left["plastic_strain"] - right["plastic_strain"])
                / scales["strain"],
                abs(left["accumulated_plastic_strain"]
                    - right["accumulated_plastic_strain"])
                / scales["strain"])
            energy_gap = max(
                energy_gap,
                abs(left["stored_energy_J_m3"]
                    - right["stored_energy_J_m3"]) / scales["energy_J_m3"],
                abs(left["cumulative_dissipation_J_m3"]
                    - right["cumulative_dissipation_J_m3"])
                / scales["energy_J_m3"],
                abs(left["cumulative_work_J_m3"]
                    - right["cumulative_work_J_m3"]) / scales["energy_J_m3"])
        case["subdivision_invariance"] = {
            "source_case": case["subdivision_of"],
            "vertex_steps": case["vertex_steps"],
            "source_vertex_steps": case["source_vertex_steps"],
            "stress_gap_scaled": stress_gap,
            "tangent_gap_scaled": tangent_gap,
            "state_gap_scaled": state_gap,
            "energy_gap_scaled": energy_gap,
        }


def hardening_comparison(cases):
    by_name = {case["name"]: case for case in cases}
    zero = by_name["inversion_ecrouissage_nul"]
    positive = by_name["inversion_ecrouissage_positif"]

    def record(case):
        steps = case["steps"]
        final = steps[-1]["engine"]
        plastic_tangents = sorted({
            step["engine"]["consistent_tangent_Pa"]
            for step in steps if step["engine"]["regime"] == "plastic"
        })
        return {
            "case": case["name"],
            "final_stress_Pa": final["stress_Pa"],
            "final_accumulated_plastic_strain":
                final["accumulated_plastic_strain"],
            "final_stored_energy_J_m3": final["stored_energy_J_m3"],
            "final_cumulative_dissipation_J_m3":
                final["cumulative_dissipation_J_m3"],
            "final_cumulative_work_J_m3": final["cumulative_work_J_m3"],
            "max_abs_stress_Pa": max(
                abs(step["engine"]["stress_Pa"]) for step in steps),
            "max_accumulated_plastic_strain": max(
                step["engine"]["accumulated_plastic_strain"]
                for step in steps),
            "plastic_tangents_Pa": plastic_tangents,
        }

    without = record(zero)
    with_hardening = record(positive)
    return {
        "path": zero["strains"],
        "without_hardening": without,
        "with_hardening": with_hardening,
        "differences_with_minus_without": {
            "final_stress_Pa":
                with_hardening["final_stress_Pa"]
                - without["final_stress_Pa"],
            "max_abs_stress_Pa":
                with_hardening["max_abs_stress_Pa"]
                - without["max_abs_stress_Pa"],
            "final_accumulated_plastic_strain":
                with_hardening["final_accumulated_plastic_strain"]
                - without["final_accumulated_plastic_strain"],
            "final_stored_energy_J_m3":
                with_hardening["final_stored_energy_J_m3"]
                - without["final_stored_energy_J_m3"],
            "final_cumulative_dissipation_J_m3":
                with_hardening["final_cumulative_dissipation_J_m3"]
                - without["final_cumulative_dissipation_J_m3"],
            "final_cumulative_work_J_m3":
                with_hardening["final_cumulative_work_J_m3"]
                - without["final_cumulative_work_J_m3"],
        },
    }


def case_summary(cases):
    summary = []
    for case in cases:
        steps = case["steps"]
        final = steps[-1]["engine"]
        summary.append({
            "name": case["name"],
            "description": case["description"],
            "step_count": len(steps),
            "material": case["material"],
            "strains": case["strains"],
            "elastic_steps": sum(
                1 for step in steps
                if step["engine"]["regime"] == "elastic"),
            "plastic_steps": sum(
                1 for step in steps
                if step["engine"]["regime"] == "plastic"),
            "final_stress_Pa": final["stress_Pa"],
            "final_accumulated_plastic_strain":
                final["accumulated_plastic_strain"],
            "final_stored_energy_J_m3": final["stored_energy_J_m3"],
            "final_cumulative_dissipation_J_m3":
                final["cumulative_dissipation_J_m3"],
            "final_cumulative_work_J_m3": final["cumulative_work_J_m3"],
            "max_stress_error_scaled":
                case["metrics"]["stress_error_scaled"],
            "max_tangent_error_scaled":
                case["metrics"]["tangent_error_scaled"],
            "max_stored_energy_error_scaled":
                case["metrics"]["stored_energy_error_scaled"],
            "max_cumulative_dissipation_error_scaled":
                case["metrics"]["cumulative_dissipation_error_scaled"],
            "max_work_incremental_error_scaled":
                case["metrics"]["work_incremental_error_scaled"],
            "max_work_cumulative_error_scaled":
                case["metrics"]["work_cumulative_error_scaled"],
        })
    return summary


def study_summary(cases):
    by_name = {case["name"]: case for case in cases}
    cycle = by_name["cycle_sept_pas"]
    final_engine = cycle["steps"][-1]["engine"]
    final_reference = cycle["steps"][-1]["reference"]
    subdivision = by_name["subdivision_branches"]["subdivision_invariance"]
    result = {
        "case_count": len(cases),
        "step_count": sum(len(case["steps"]) for case in cases),
        "regime_mismatch_count": sum(
            case["metrics"]["regime_mismatch_count"] for case in cases),
        "max_subdivision_stress_gap_scaled":
            subdivision["stress_gap_scaled"],
        "max_subdivision_tangent_gap_scaled":
            subdivision["tangent_gap_scaled"],
        "max_subdivision_state_gap_scaled":
            subdivision["state_gap_scaled"],
        "max_subdivision_energy_gap_scaled":
            subdivision["energy_gap_scaled"],
        "seven_step_final": {
            "engine": {
                "stress_Pa": final_engine["stress_Pa"],
                "accumulated_plastic_strain":
                    final_engine["accumulated_plastic_strain"],
                "stored_energy_J_m3":
                    final_engine["stored_energy_J_m3"],
                "cumulative_dissipation_J_m3":
                    final_engine["cumulative_dissipation_J_m3"],
                "cumulative_work_J_m3":
                    final_engine["cumulative_work_J_m3"],
            },
            "reference": {
                "stress_Pa": final_reference["stress_Pa"],
                "accumulated_plastic_strain":
                    final_reference["accumulated_plastic_strain"],
                "stored_energy_J_m3":
                    final_reference["stored_energy_J_m3"],
                "cumulative_dissipation_J_m3":
                    final_reference["cumulative_dissipation_J_m3"],
                "cumulative_work_J_m3":
                    final_reference["cumulative_work_J_m3"],
            },
        },
    }
    for field, threshold_key in SUMMARY_THRESHOLD_KEYS.items():
        if threshold_key in ERROR_METRICS:
            result[field] = max(
                case["metrics"][threshold_key] for case in cases)
    return result


def source_files(patterns=POINT_SOURCE_PATTERNS):
    files = []
    for pattern in patterns:
        found = sorted(
            path.relative_to(REPOSITORY).as_posix()
            for path in REPOSITORY.glob(pattern) if path.is_file())
        if not found:
            raise RuntimeError(f"aucune source ne correspond à {pattern}")
        for name in found:
            if name not in files:
                files.append(name)
    return files


def sources_sha256(patterns=POINT_SOURCE_PATTERNS):
    digest = hashlib.sha256()
    for name in source_files(patterns):
        content = (REPOSITORY / name).read_bytes()
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


def first_line(command):
    try:
        output = subprocess.run(command, capture_output=True, text=True)
        return output.stdout.splitlines()[0]
    except (OSError, IndexError):
        return "unknown"


def provenance(binary):
    blood = os.environ.get("BLOOD", str(Path.home() / ".local" / "bin" / "blood"))
    try:
        binary_label = binary.relative_to(REPOSITORY).as_posix()
    except ValueError:
        binary_label = binary.name
    return {
        "point_sources": source_files(),
        "point_sources_sha256": sources_sha256(),
        "binary": binary_label,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "blood_version": first_line([blood, "--version"]),
        "python_version": platform.python_version(),
        "commands": list(COMMANDS),
    }


def thresholds():
    return {
        "stress_error_scaled": 1e-12,
        "tangent_error_scaled": 1e-12,
        "strain_target_error_scaled": 1e-12,
        "strain_increment_error_scaled": 1e-12,
        "plastic_strain_error_scaled": 1e-12,
        "accumulated_plastic_strain_error_scaled": 1e-12,
        "current_yield_error_scaled": 1e-12,
        "dissipation_increment_error_scaled": 1e-12,
        "cumulative_dissipation_error_scaled": 1e-12,
        "stored_energy_error_scaled": 1e-12,
        "work_incremental_error_scaled": 1e-12,
        "work_cumulative_error_scaled": 1e-12,
        "regime_mismatch_count_max": 0,
        "plateau_stress_change_scaled": 1e-12,
        "plateau_state_change_scaled": 1e-12,
        "plateau_energy_change_scaled": 1e-12,
        "plateau_dissipation_J_m3": 0.0,
        "subdivision_stress_gap_scaled": 1e-12,
        "subdivision_tangent_gap_scaled": 1e-12,
        "subdivision_state_gap_scaled": 1e-12,
        "subdivision_energy_gap_scaled": 1e-12,
    }


def _nonnegative_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0.0)


def check_steps(case, spec, limits, failures):
    reference = exact_history(spec["young"], spec["yield"], spec["hardening"],
                              spec["strains"])["steps"]
    scales = _scales(spec, reference)
    steps = case.get("steps", [])
    if len(steps) != len(reference) or case.get("scales") != scales:
        failures.append(f"{spec['name']}: pas ou échelles incohérents")
        return
    previous = 0.0
    for i, (row, exact) in enumerate(zip(steps, reference), 1):
        try:
            engine = row["engine"]
            errors = step_errors(engine, exact, scales, previous)
            previous = engine["stored_energy_J_m3"]
            if (row["step"] == i and row["reference"] == json_ready(exact)
                    and row["regime_match"] is True and engine["regime"] == exact["regime"]
                    and row["errors_scaled"] == errors
                    and all(value <= limits[key] for key, value in errors.items())):
                continue
        except (KeyError, TypeError, OverflowError):
            pass
        failures.append(f"{spec['name']}: données incohérentes au pas {i}")


def check_report(report, limits, failures):
    expected_specs = build_cases()
    expected_names = [spec["name"] for spec in expected_specs]
    spec_by_name = {spec["name"]: spec for spec in expected_specs}
    cases = report.get("cases", [])
    names = [case.get("name") for case in cases]
    if names != expected_names:
        failures.append(
            f"cases: attendu {expected_names}, obtenu {names}")
    for case in cases:
        prefix = case.get("name", "?")
        spec = spec_by_name.get(case.get("name"))
        if spec is not None:
            check_steps(case, spec, limits, failures)
        if (spec is not None and "repeated_steps" in spec
                and "plateau_check" not in case):
            failures.append(f"{prefix}: plateau_check manquant")
        if (spec is not None and "subdivision" in spec
                and "subdivision_invariance" not in case):
            failures.append(
                f"{prefix}: subdivision_invariance manquante")
        metrics = case.get("metrics", {})
        for key in ERROR_THRESHOLD_KEYS:
            value = metrics.get(key)
            if not _nonnegative_number(value):
                failures.append(f"{prefix}: {key} absent ou invalide")
            elif value > limits[key]:
                failures.append(
                    f"{prefix}: {key} = {value:.3e} > {limits[key]:.3e}")
        mismatches = metrics.get("regime_mismatch_count")
        if mismatches != limits["regime_mismatch_count_max"]:
            failures.append(
                f"{prefix}: regime_mismatch_count = {mismatches!r}")
        if not case.get("reference_identities_exact", False):
            failures.append(
                f"{prefix}: identités rationnelles du travail non exactes")
        plateau = case.get("plateau_check")
        if plateau is not None:
            for field, threshold_key in (
                    ("stress_change_scaled", "plateau_stress_change_scaled"),
                    ("state_change_scaled", "plateau_state_change_scaled"),
                    ("energy_change_scaled", "plateau_energy_change_scaled"),
                    ("tangent_error_scaled", "tangent_error_scaled")):
                value = plateau.get(field)
                if not _nonnegative_number(value):
                    failures.append(
                        f"{prefix}/plateau: {field} absent ou invalide")
                elif value > limits[threshold_key]:
                    failures.append(
                        f"{prefix}/plateau: {field} = {value:.3e} > "
                        f"{limits[threshold_key]:.3e}")
            dissipation = plateau.get("dissipation_increment_J_m3")
            if not _nonnegative_number(dissipation):
                failures.append(
                    f"{prefix}/plateau: dissipation_increment_J_m3 invalide")
            elif dissipation > limits["plateau_dissipation_J_m3"]:
                failures.append(
                    f"{prefix}/plateau: dissipation_increment_J_m3 = "
                    f"{dissipation:.3e} > "
                    f"{limits['plateau_dissipation_J_m3']:.3e}")
            if plateau.get("regime") != "elastic":
                failures.append(
                    f"{prefix}/plateau: régime répété "
                    f"{plateau.get('regime')!r} au lieu de 'elastic'")
        subdivision = case.get("subdivision_invariance")
        if subdivision is not None:
            for field, threshold_key in (
                    ("stress_gap_scaled", "subdivision_stress_gap_scaled"),
                    ("tangent_gap_scaled", "subdivision_tangent_gap_scaled"),
                    ("state_gap_scaled", "subdivision_state_gap_scaled"),
                    ("energy_gap_scaled", "subdivision_energy_gap_scaled")):
                value = subdivision.get(field)
                if not _nonnegative_number(value):
                    failures.append(
                        f"{prefix}/subdivision: {field} absent ou invalide")
                elif value > limits[threshold_key]:
                    failures.append(
                        f"{prefix}/subdivision: {field} = {value:.3e} > "
                        f"{limits[threshold_key]:.3e}")
    summary = report.get("summary", {})
    for field, threshold_key in SUMMARY_THRESHOLD_KEYS.items():
        value = summary.get(field)
        if not _nonnegative_number(value):
            failures.append(f"summary: {field} absent ou invalide")
        elif value > limits[threshold_key]:
            failures.append(
                f"summary: {field} = {value:.3e} > "
                f"{limits[threshold_key]:.3e}")
    if summary.get("regime_mismatch_count") != 0:
        failures.append(
            f"summary: regime_mismatch_count = "
            f"{summary.get('regime_mismatch_count')!r}")
    if not report.get("hardening_comparison"):
        failures.append("hardening_comparison absent")


def finite(value):
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def build_report(binary):
    cases = [measure_case(spec, binary) for spec in build_cases()]
    add_subdivision_invariance(cases)
    limits = thresholds()
    report = {
        "study": "point_materiel_plastique_uniaxial",
        "units": {
            "stress": "Pa",
            "strain": "1",
            "modulus": "Pa",
            "energy_density": "J/m^3",
        },
        "provenance": provenance(binary),
        "thresholds": limits,
        "cases": cases,
        "case_summary": case_summary(cases),
        "hardening_comparison": hardening_comparison(cases),
        "summary": study_summary(cases),
        "failures": [],
        "passed": False,
    }
    failures = []
    check_report(report, limits, failures)
    report["failures"] = failures
    report["passed"] = not failures
    report["verdict"] = "PASS" if not failures else "FAIL"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--binary", type=Path,
        default=REPOSITORY / "plastic" / "build" / "plastic")
    parser.add_argument("--json", type=Path,
                        help="écrit le rapport complet dans ce fichier")
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        print(
            f"binaire plastic introuvable ou non exécutable : {binary} ; "
            "construire avec make -C plastic plastic",
            file=sys.stderr)
        return 2
    report = build_report(binary)
    if not finite(report):
        print("valeur non finie dans le rapport", file=sys.stderr)
        return 1
    text = json.dumps(
        report, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    for case in report["cases"]:
        print(
            f"{case['name']} pas={len(case['steps'])} "
            f"sigma_max={case['metrics']['stress_error_scaled']:.3e} "
            f"tan_max={case['metrics']['tangent_error_scaled']:.3e} "
            f"travail_max={case['metrics']['work_cumulative_error_scaled']:.3e}",
            file=sys.stderr)
    if report["failures"]:
        for failure in report["failures"]:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("plastic validation PASS", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
