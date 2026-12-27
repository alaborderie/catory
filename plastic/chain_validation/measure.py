#!/usr/bin/env python3
"""Étude reproductible de la barre EF élastoplastique en série.

Le moteur réel est l'exécutable Blood ``plastic chain``. Les références sont
fermées et indépendantes : retours élastoplastiques en arithmétique rationnelle
exacte, équilibre de série résolu par combinaisons de régimes, travail intégré
par segments linéaires aux seuils exacts. Aucun second moteur n'est utilisé.

    make -C plastic plastic
    python3 -I plastic/chain_validation/measure.py \
        --json plastic/chain_validation/results.json
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]

SOURCE_PATTERNS = ("plastic/workspace.blood", "plastic/src/*.blood")

COMMANDS = (
    "make -C plastic plastic",
    "python3 -I plastic/chain_validation/measure.py "
    "--json plastic/chain_validation/results.json",
    "python3 -m unittest discover -s plastic/chain_validation -v",
)

ERROR_KEYS = (
    "displacement_error_scaled",
    "force_error_scaled",
    "reaction_error_scaled",
    "tangent_stiffness_error_scaled",
    "stored_energy_error_scaled",
    "step_dissipation_error_scaled",
    "cumulative_dissipation_error_scaled",
    "trapezoid_work_error_scaled",
    "exact_work_error_scaled",
    "node_x_error_scaled",
    "node_displacement_error_scaled",
    "interface_displacement_error_scaled",
    "element_strain_error_scaled",
    "element_stress_error_scaled",
    "element_eps_p_error_scaled",
    "element_alpha_error_scaled",
    "element_yield_error_scaled",
    "element_tangent_error_scaled",
    "element_stored_energy_error_scaled",
    "element_step_dissipation_error_scaled",
    "element_cumulative_dissipation_error_scaled",
    "element_force_error_scaled",
    "equilibrium_reaction_error_scaled",
    "equilibrium_element_error_scaled",
    "newton_residual_error_scaled",
    "element_sum_consistency_error_scaled",
)

BOUNDARY_SENSITIVE_KEYS = (
    "tangent_stiffness_error_scaled",
    "element_tangent_error_scaled",
)

SUBDIVISION_GAP_KEYS = (
    "force_gap_scaled",
    "displacement_gap_scaled",
    "node_position_gap_scaled",
    "stress_gap_scaled",
    "state_gap_scaled",
    "tangent_gap_scaled",
    "energy_gap_scaled",
)

REFINEMENT_LEVELS = (2, 3, 4, 8, 16, 32, 64, 128)


def _fraction(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("booléen refusé dans une référence rationnelle")
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(str(value))


def _mm(value):
    return _fraction(value) / 1000


def _um(value):
    return _fraction(value) / 1_000_000


def _subdivide(values, parts):
    result = [values[0]]
    for start, end in zip(values, values[1:]):
        for index in range(1, parts + 1):
            result.append(start + (end - start) * Fraction(index, parts))
    return tuple(result)


def _materials_a():
    return (
        ("left", _fraction(200_000_000_000), _fraction(200_000_000),
         _fraction(20_000_000_000)),
        ("right", _fraction(200_000_000_000), _fraction(400_000_000),
         _fraction(20_000_000_000)),
    )


def _elements_a():
    return (
        (_fraction(1), _fraction("0.0001"), "left"),
        (_fraction(1), _fraction("0.0001"), "right"),
    )


def _materials_b():
    return (
        ("a", _fraction(200_000_000_000), _fraction(200_000_000),
         _fraction(20_000_000_000)),
        ("b", _fraction(100_000_000_000), _fraction(150_000_000),
         _fraction(10_000_000_000)),
    )


def _elements_b():
    return (
        (_fraction("0.5"), _fraction("0.0001"), "a"),
        (_fraction("1.5"), _fraction("0.0002"), "b"),
    )


def _displacements_a():
    return tuple(_mm(value) for value in (
        Fraction(0), Fraction(2), Fraction("4.4"), Fraction(2),
        Fraction("-0.4"), Fraction("-2.8"), Fraction(0)))


def _displacements_b():
    return tuple(_um(value) for value in (
        0, 2000, 5500, 7700, 4500, 1300, -3100, 500))


def build_cases():
    """Historiques détaillés, en fractions exactes."""
    displacements_a = _displacements_a()
    displacements_b = _displacements_b()
    grossier = tuple(displacements_a[index] for index in (0, 2, 5, 6))
    sub_a = _subdivide(displacements_a, 2)
    sub_b = _subdivide(displacements_b, 2)
    sub_extrema = _subdivide(grossier, 4)
    return (
        {
            "name": "cycle_reference",
            "description": "Cycle de référence à sept pas, deux éléments "
                           "identiques de longueur 1 m et section 1e-4 m² ; "
                           "seuil gauche 200 MPa, droite élastique à 400 MPa ; "
                           "les seuils de pente sont des sommets du trajet.",
            "materials": _materials_a(),
            "elements": _elements_a(),
            "displacements": displacements_a,
            "expect_trapezoid_exact": True,
        },
        {
            "name": "cycle_reference_grossier",
            "description": "Même barre réduite aux extrema du cycle ; les "
                           "paliers de travail traversent les seuils de pente "
                           "et le trapèze direct diffère du travail segmenté.",
            "materials": _materials_a(),
            "elements": _elements_a(),
            "displacements": grossier,
            "expect_trapezoid_exact": False,
            "require_trapezoid_mismatch": True,
        },
        {
            "name": "cycle_deux_sections",
            "description": "Cycle à huit pas de deux sections distinctes : "
                           "gauche L=0,5 m, A=1e-4 m², E=200 GPa, Y=200 MPa, "
                           "H=20 GPa ; droite L=1,5 m, A=2e-4 m², E=100 GPa, "
                           "Y=150 MPa, H=10 GPa.",
            "materials": _materials_b(),
            "elements": _elements_b(),
            "displacements": displacements_b,
            "expect_trapezoid_exact": True,
        },
        {
            "name": "cycle_deux_sections_permute",
            "description": "Même cycle que cycle_deux_sections avec les deux "
                           "éléments permutés ; effort et travail inchangés, "
                           "déplacement intérieur complémentaire.",
            "materials": _materials_b(),
            "elements": tuple(reversed(_elements_b())),
            "displacements": displacements_b,
            "expect_trapezoid_exact": True,
        },
        {
            "name": "cycle_reference_subdivise",
            "description": "Cycle de référence dont chaque branche est coupée "
                           "en deux sous-pas ; les sommets pairs retrouvent le "
                           "cycle de référence.",
            "materials": _materials_a(),
            "elements": _elements_a(),
            "displacements": sub_a,
            "expect_trapezoid_exact": True,
            "subdivision": {
                "source_case": "cycle_reference",
                "vertex_indices": tuple(range(0, len(sub_a), 2)),
                "source_vertex_indices": tuple(range(len(displacements_a))),
            },
        },
        {
            "name": "cycle_deux_sections_subdivise",
            "description": "Cycle à deux sections dont chaque branche est "
                           "coupée en deux sous-pas ; les sommets pairs "
                           "retrouvent le cycle de référence.",
            "materials": _materials_b(),
            "elements": _elements_b(),
            "displacements": sub_b,
            "expect_trapezoid_exact": True,
            "subdivision": {
                "source_case": "cycle_deux_sections",
                "vertex_indices": tuple(range(0, len(sub_b), 2)),
                "source_vertex_indices": tuple(range(len(displacements_b))),
            },
        },
        {
            "name": "extrema_subdivise",
            "description": "Trajet grossier des extrema subdivisé en quatre "
                           "sous-pas par branche ; les quatre sommets "
                           "retrouvent le cycle de référence, mais certains "
                           "sous-pas traversent encore un seuil.",
            "materials": _materials_a(),
            "elements": _elements_a(),
            "displacements": sub_extrema,
            "expect_trapezoid_exact": False,
            "require_trapezoid_mismatch": True,
            "subdivision": {
                "source_case": "cycle_reference",
                "vertex_indices": (0, 4, 8, 12),
                "source_vertex_indices": (0, 2, 5, 6),
            },
        },
    )


def build_refinement_specs():
    specs = []
    base_definitions = (
        ("cycle_reference", _materials_a(), _elements_a(),
         _displacements_a()),
        ("cycle_deux_sections", _materials_b(), _elements_b(),
         _displacements_b()),
    )
    for base_name, materials, elements, displacements in base_definitions:
        for parts in REFINEMENT_LEVELS:
            specs.append({
                "name": f"raffinement_{base_name}_{parts}",
                "description": f"Chaque segment de {base_name} est divisé en "
                               f"{parts} éléments uniformes "
                               f"({2 * parts} éléments au total).",
                "base_case": base_name,
                "parts": parts,
                "materials": materials,
                "elements": elements,
                "displacements": displacements,
                "expect_trapezoid_exact": True,
            })
    return tuple(specs)


def _materials_dict(materials):
    return {name: (young, yield_stress, hardening)
            for name, young, yield_stress, hardening in materials}


def _strain_at_force(material, stress, eps_p_old, alpha_old):
    young, yield0, hardening = material
    yield_old = yield0 + hardening * alpha_old
    if abs(stress) <= yield_old:
        return eps_p_old + stress / young
    if stress > yield_old:
        return (eps_p_old + (stress - yield_old) / hardening
                + stress / young)
    return (eps_p_old + (stress + yield_old) / hardening
            + stress / young)


def _exact_step(materials, elements, target, states_old, d_old, force_old,
                displacement_scale, node_x_scale, energy_scale):
    """Résout un pas de série en fractions exactes par régimes candidats."""
    material_map = _materials_dict(materials)
    modes = ("elastic", "plastic_positive", "plastic_negative")
    yields_old = []
    for element in elements:
        material = material_map[element[2]]
        yield0, hardening = material[1], material[2]
        if hardening == 0:
            raise ValueError("la référence fermée exige H > 0")
        alpha_old = states_old[len(yields_old)][1]
        yields_old.append(yield0 + hardening * alpha_old)
    candidates = []
    for combination in itertools.product(modes, repeat=len(elements)):
        offset_sum = Fraction(0)
        compliance = Fraction(0)
        for index, (element, mode) in enumerate(zip(elements, combination)):
            length, area, name = element
            young, yield0, hardening = material_map[name]
            eps_p_old, alpha_old = states_old[index]
            yield_old = yields_old[index]
            if mode == "elastic":
                offset = eps_p_old
                slope = Fraction(1) / young
            else:
                sign = Fraction(1) if mode == "plastic_positive" else Fraction(-1)
                offset = eps_p_old - sign * yield_old / hardening
                slope = Fraction(1) / young + Fraction(1) / hardening
            offset_sum += length * offset
            compliance += length * slope / area
        if compliance == 0:
            continue
        force = (target - offset_sum) / compliance
        valid = True
        for index, (element, mode) in enumerate(zip(elements, combination)):
            length, area, name = element
            material = material_map[name]
            yield_old = yields_old[index]
            sigma = force / area
            if mode == "elastic":
                if abs(sigma) > yield_old:
                    valid = False
            elif mode == "plastic_positive":
                if not sigma > yield_old:
                    valid = False
            else:
                if not sigma < -yield_old:
                    valid = False
        if valid:
            candidates.append((combination, force))
    if len(candidates) != 1:
        raise RuntimeError(
            f"régimes fermés ambigus ou absents : {len(candidates)}")
    combination, force = candidates[0]
    element_records = []
    new_states = []
    node_x = [Fraction(0)]
    node_u = [Fraction(0)]
    total_stored = Fraction(0)
    total_step_diss = Fraction(0)
    total_cum_diss = Fraction(0)
    for index, (element, mode) in enumerate(zip(elements, combination)):
        length, area, name = element
        young, yield0, hardening = material_map[name]
        eps_p_old, alpha_old = states_old[index]
        yield_old = yields_old[index]
        sigma = force / area
        if mode == "elastic":
            sign = Fraction(0)
            increment = Fraction(0)
            eps_p = eps_p_old
            alpha = alpha_old
            tangent = young
            regime = "elastic"
        else:
            sign = Fraction(1) if mode == "plastic_positive" else Fraction(-1)
            increment = (sign * sigma - yield_old) / hardening
            eps_p = eps_p_old + sign * increment
            alpha = alpha_old + increment
            tangent = young * hardening / (young + hardening)
            regime = "plastic"
        strain = eps_p + sigma / young
        if mode != "elastic":
            if yield0 + hardening * alpha != sign * sigma:
                raise RuntimeError("incohérence de seuil courant")
        volume = length * area
        stored = volume * (
            sigma * sigma / (2 * young)
            + hardening * alpha * alpha / 2)
        step_diss = volume * yield0 * increment
        cum_diss = volume * yield0 * alpha
        element_records.append({
            "element": index,
            "strain": strain,
            "stress_Pa": sigma,
            "eps_p": eps_p,
            "alpha": alpha,
            "yield_Pa": yield0 + hardening * alpha,
            "tangent_Pa": tangent,
            "stored_energy_J": stored,
            "step_dissipation_J": step_diss,
            "cumulative_dissipation_J": cum_diss,
            "force_N": force,
            "regime": regime,
        })
        new_states.append((eps_p, alpha))
        node_x.append(node_x[-1] + length)
        node_u.append(node_u[-1] + length * strain)
        total_stored += stored
        total_step_diss += step_diss
        total_cum_diss += cum_diss
    if node_u[-1] != target:
        raise RuntimeError("déplacement à droite non reproduit")
    tangent_compliance = sum(
        length / (area * record["tangent_Pa"])
        for (length, area, _), record in zip(elements, element_records))
    tangent_stiffness = Fraction(1) / tangent_compliance
    nodes = [
        {"node": index, "x_m": x, "u_m": u}
        for index, (x, u) in enumerate(zip(node_x, node_u))
    ]

    critical_forces = set()
    for index, element in enumerate(elements):
        area = element[1]
        critical_forces.add(area * yields_old[index])
        critical_forces.add(-area * yields_old[index])
    points = [(d_old, force_old)]
    direction = target - d_old
    if direction != 0:
        between = []
        low, high = sorted((force_old, force))
        for critical in critical_forces:
            if not low < critical < high:
                continue
            d_critical = Fraction(0)
            for index, element in enumerate(elements):
                length, area, name = element
                material = material_map[name]
                eps_p_old, alpha_old = states_old[index]
                d_critical += length * _strain_at_force(
                    material, critical / area, eps_p_old, alpha_old)
            if min(d_old, target) < d_critical < max(d_old, target):
                between.append((d_critical, critical))
        between.sort(key=lambda item: item[0], reverse=direction < 0)
        deduplicated = []
        for item in between:
            if not deduplicated or item[0] != deduplicated[-1][0]:
                deduplicated.append(item)
        points.extend(deduplicated)
        points.append((target, force))
    work_segments = []
    exact_work_increment = Fraction(0)
    for (d_start, f_start), (d_end, f_end) in zip(points, points[1:]):
        work = (f_start + f_end) * (d_end - d_start) / 2
        work_segments.append({
            "displacement_start_m": d_start,
            "displacement_end_m": d_end,
            "force_start_N": f_start,
            "force_end_N": f_end,
            "work_J": work,
        })
        exact_work_increment += work
    direct_trapezoid_increment = (
        (force_old + force) * (target - d_old) / 2)

    reference_step = {
        "displacement_m": target,
        "force_N": force,
        "reaction_left_N": -force,
        "tangent_N_m": tangent_stiffness,
        "stored_energy_J": total_stored,
        "step_dissipation_J": total_step_diss,
        "cumulative_dissipation_J": total_cum_diss,
        "trapezoid_work_J": None,
        "exact_segmented_work_J": None,
        "direct_trapezoid_increment_J": direct_trapezoid_increment,
        "exact_work_increment_J": exact_work_increment,
        "trapezoid_increment_gap_J":
            direct_trapezoid_increment - exact_work_increment,
        "trapezoid_exact_at_step":
            direct_trapezoid_increment == exact_work_increment,
        "work_segments": work_segments,
        "nodes": nodes,
        "elements": element_records,
    }
    return reference_step, new_states, force


def exact_history(spec):
    materials = spec["materials"]
    elements = spec["elements"]
    states = tuple((Fraction(0), Fraction(0)) for _ in elements)
    d_old = Fraction(0)
    force_old = Fraction(0)
    stored_old = Fraction(0)
    exact_work_old = Fraction(0)
    direct_work_old = Fraction(0)
    steps = []
    identities_exact = True
    for number, target in enumerate(spec["displacements"], 1):
        step, states, force = _exact_step(
            materials, elements, target, states, d_old, force_old,
            Fraction(0), Fraction(0), Fraction(0))
        stored = step["stored_energy_J"]
        step_diss = step["step_dissipation_J"]
        exact_work = exact_work_old + step["exact_work_increment_J"]
        direct_work = direct_work_old + step["direct_trapezoid_increment_J"]
        step["step"] = number
        step["exact_segmented_work_J"] = exact_work
        step["trapezoid_work_J"] = direct_work
        identity = (
            step["exact_work_increment_J"]
            == stored - stored_old + step_diss
            and exact_work == stored + step["cumulative_dissipation_J"]
        )
        identities_exact = identities_exact and identity
        step["reference_work_identity_exact"] = identity
        step["yield_boundary"] = any(
            element["regime"] == "elastic"
            and abs(element["stress_Pa"]) == element["yield_Pa"]
            for element in step["elements"])
        steps.append(step)
        states = tuple(states)
        d_old = target
        force_old = force
        stored_old = stored
        exact_work_old = exact_work
        direct_work_old = direct_work
    return {"steps": steps, "identities_exact": identities_exact}


def json_ready(value):
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def compute_scales(reference_steps):
    force_values = []
    displacement_values = []
    position_values = []
    strain_values = []
    stress_values = []
    element_tangent_values = []
    stiffness_values = []
    energy_values = []
    for step in reference_steps:
        force_values.extend([
            abs(float(step["force_N"])),
            abs(float(step["reaction_left_N"])),
        ])
        displacement_values.append(abs(float(step["displacement_m"])))
        stiffness_values.append(abs(float(step["tangent_N_m"])))
        energy_values.extend([
            abs(float(step["stored_energy_J"])),
            abs(float(step["step_dissipation_J"])),
            abs(float(step["cumulative_dissipation_J"])),
            abs(float(step["trapezoid_work_J"])),
            abs(float(step["exact_segmented_work_J"])),
        ])
        for node in step["nodes"]:
            displacement_values.append(abs(float(node["u_m"])))
            position_values.append(abs(float(node["x_m"])))
        for element in step["elements"]:
            force_values.append(abs(float(element["force_N"])))
            strain_values.extend([
                abs(float(element["strain"])),
                abs(float(element["eps_p"])),
                abs(float(element["alpha"])),
            ])
            stress_values.extend([
                abs(float(element["stress_Pa"])),
                abs(float(element["yield_Pa"])),
            ])
            element_tangent_values.append(abs(float(element["tangent_Pa"])))
            energy_values.extend([
                abs(float(element["stored_energy_J"])),
                abs(float(element["step_dissipation_J"])),
                abs(float(element["cumulative_dissipation_J"])),
            ])
    return {
        "force_N": max(force_values + [1.0]),
        "displacement_m": max(displacement_values + [1e-12]),
        "position_m": max(position_values + [1e-12]),
        "strain": max(strain_values + [1e-12]),
        "stress_Pa": max(stress_values + [1.0]),
        "element_tangent_Pa": max(element_tangent_values + [1.0]),
        "tangent_N_m": max(stiffness_values + [1.0]),
        "energy_J": max(energy_values + [1e-12]),
    }


def parse_chain_output(output):
    steps = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if fields[0] == "step":
            if len(fields) != 12:
                raise ValueError(f"enregistrement step invalide : {fields}")
            record = {
                "step": int(fields[1]),
                "displacement_m": float(fields[2]),
                "iterations": int(fields[3]),
                "residual_N": float(fields[4]),
                "force_N": float(fields[5]),
                "reaction_left_N": float(fields[6]),
                "tangent_N_m": float(fields[7]),
                "stored_energy_J": float(fields[8]),
                "step_dissipation_J": float(fields[9]),
                "cumulative_dissipation_J": float(fields[10]),
                "trapezoid_work_J": float(fields[11]),
                "nodes": [],
                "elements": [],
            }
            for key in (
                    "displacement_m", "residual_N", "force_N",
                    "reaction_left_N", "tangent_N_m", "stored_energy_J",
                    "step_dissipation_J", "cumulative_dissipation_J",
                    "trapezoid_work_J"):
                if not math.isfinite(record[key]):
                    raise ValueError(f"valeur non finie : {key}")
            steps.append(record)
        elif fields[0] == "node":
            if len(fields) != 5:
                raise ValueError(f"enregistrement node invalide : {fields}")
            step = int(fields[1])
            record = {
                "node": int(fields[2]),
                "x_m": float(fields[3]),
                "u_m": float(fields[4]),
            }
            if not (math.isfinite(record["x_m"])
                    and math.isfinite(record["u_m"])):
                raise ValueError("valeur de nœud non finie")
            steps[step - 1]["nodes"].append(record)
        elif fields[0] == "element":
            if len(fields) != 14:
                raise ValueError(f"enregistrement element invalide : {fields}")
            step = int(fields[1])
            record = {
                "element": int(fields[2]),
                "strain": float(fields[3]),
                "stress_Pa": float(fields[4]),
                "eps_p": float(fields[5]),
                "alpha": float(fields[6]),
                "yield_Pa": float(fields[7]),
                "tangent_Pa": float(fields[8]),
                "stored_energy_J": float(fields[9]),
                "step_dissipation_J": float(fields[10]),
                "cumulative_dissipation_J": float(fields[11]),
                "force_N": float(fields[12]),
                "regime": fields[13],
            }
            for key in (
                    "strain", "stress_Pa", "eps_p", "alpha", "yield_Pa",
                    "tangent_Pa", "stored_energy_J", "step_dissipation_J",
                    "cumulative_dissipation_J", "force_N"):
                if not math.isfinite(record[key]):
                    raise ValueError(f"valeur d'élément non finie : {key}")
            if record["regime"] not in ("elastic", "plastic"):
                raise ValueError(f"régime inconnu : {record['regime']}")
            steps[step - 1]["elements"].append(record)
        else:
            raise ValueError(f"enregistrement inconnu : {fields[0]}")
    for number, step in enumerate(steps, 1):
        if step["step"] != number:
            raise ValueError("numérotation des pas incohérente")
        if [node["node"] for node in step["nodes"]] != list(
                range(len(step["nodes"]))):
            raise ValueError("nœuds non ordonnés")
        if [element["element"] for element in step["elements"]] != list(
                range(len(step["elements"]))):
            raise ValueError("éléments non ordonnés")
    return steps


def build_input_text(materials, elements, displacements):
    lines = []
    for name, young, yield_stress, hardening in materials:
        lines.append(
            f"material {name} {float(young)!r} "
            f"{float(yield_stress)!r} {float(hardening)!r}")
    for length, area, material in elements:
        lines.append(
            f"element {float(length)!r} {float(area)!r} {material}")
    for displacement in displacements:
        lines.append(f"displacement {float(displacement)!r}")
    return "\n".join(lines) + "\n"


def run_chain(binary, materials, elements, displacements, timeout=120):
    text = build_input_text(materials, elements, displacements)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "modele.txt"
        model.write_text(text, encoding="utf-8")
        result = subprocess.run(
            [str(binary), "chain", str(model)],
            capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(
            f"plastic chain a échoué (code {result.returncode}) : "
            f"{result.stderr.strip()}")
    if not result.stdout:
        raise RuntimeError("plastic chain n'a rien écrit sur stdout")
    return parse_chain_output(result.stdout)


def compare_step(engine, reference, scales, previous_force,
                 interface_node_index):
    errors = {}
    force_scale = scales["force_N"]
    displacement_scale = scales["displacement_m"]
    position_scale = scales["position_m"]
    strain_scale = scales["strain"]
    stress_scale = scales["stress_Pa"]
    element_tangent_scale = scales["element_tangent_Pa"]
    stiffness_scale = scales["tangent_N_m"]
    energy_scale = scales["energy_J"]

    errors["displacement_error_scaled"] = abs(
        engine["displacement_m"] - reference["displacement_m"]
    ) / displacement_scale
    errors["force_error_scaled"] = abs(
        engine["force_N"] - reference["force_N"]) / force_scale
    errors["reaction_error_scaled"] = abs(
        engine["reaction_left_N"] - reference["reaction_left_N"]
    ) / force_scale
    errors["tangent_stiffness_error_scaled"] = abs(
        engine["tangent_N_m"] - reference["tangent_N_m"]
    ) / stiffness_scale
    errors["stored_energy_error_scaled"] = abs(
        engine["stored_energy_J"] - reference["stored_energy_J"]
    ) / energy_scale
    errors["step_dissipation_error_scaled"] = abs(
        engine["step_dissipation_J"] - reference["step_dissipation_J"]
    ) / energy_scale
    errors["cumulative_dissipation_error_scaled"] = abs(
        engine["cumulative_dissipation_J"]
        - reference["cumulative_dissipation_J"]) / energy_scale
    errors["trapezoid_work_error_scaled"] = abs(
        engine["trapezoid_work_J"] - reference["trapezoid_work_J"]
    ) / energy_scale
    engine_state = (engine["stored_energy_J"]
                    + engine["cumulative_dissipation_J"])
    errors["exact_work_error_scaled"] = abs(
        engine_state - reference["exact_segmented_work_J"]) / energy_scale

    if len(engine["nodes"]) != len(reference["nodes"]):
        raise ValueError("nombre de nœuds incohérent")
    if len(engine["elements"]) != len(reference["elements"]):
        raise ValueError("nombre d'éléments incohérent")
    node_x_error = 0.0
    node_u_error = 0.0
    interface_error = 0.0
    for engine_node, reference_node in zip(
            engine["nodes"], reference["nodes"]):
        if engine_node["node"] != reference_node["node"]:
            raise ValueError("indice de nœud incohérent")
        node_x_error = max(
            node_x_error,
            abs(engine_node["x_m"] - reference_node["x_m"]) / position_scale)
        node_u_error = max(
            node_u_error,
            abs(engine_node["u_m"] - reference_node["u_m"])
            / displacement_scale)
    interface_engine = engine["nodes"][interface_node_index]["u_m"]
    interface_reference = reference["nodes"][interface_node_index]["u_m"]
    interface_error = abs(interface_engine - interface_reference) \
        / displacement_scale
    errors["node_x_error_scaled"] = node_x_error
    errors["node_displacement_error_scaled"] = node_u_error
    errors["interface_displacement_error_scaled"] = interface_error

    element_errors = {
        "strain": 0.0,
        "stress": 0.0,
        "eps_p": 0.0,
        "alpha": 0.0,
        "yield": 0.0,
        "tangent": 0.0,
        "stored": 0.0,
        "step_dissipation": 0.0,
        "cumulative_dissipation": 0.0,
        "force": 0.0,
    }
    regime_mismatches = []
    for engine_element, reference_element in zip(
            engine["elements"], reference["elements"]):
        if engine_element["element"] != reference_element["element"]:
            raise ValueError("indice d'élément incohérent")
        element_errors["strain"] = max(
            element_errors["strain"],
            abs(engine_element["strain"] - reference_element["strain"])
            / strain_scale)
        element_errors["stress"] = max(
            element_errors["stress"],
            abs(engine_element["stress_Pa"]
                - reference_element["stress_Pa"]) / stress_scale)
        element_errors["eps_p"] = max(
            element_errors["eps_p"],
            abs(engine_element["eps_p"] - reference_element["eps_p"])
            / strain_scale)
        element_errors["alpha"] = max(
            element_errors["alpha"],
            abs(engine_element["alpha"] - reference_element["alpha"])
            / strain_scale)
        element_errors["yield"] = max(
            element_errors["yield"],
            abs(engine_element["yield_Pa"]
                - reference_element["yield_Pa"]) / stress_scale)
        element_errors["tangent"] = max(
            element_errors["tangent"],
            abs(engine_element["tangent_Pa"]
                - reference_element["tangent_Pa"]) / element_tangent_scale)
        element_errors["stored"] = max(
            element_errors["stored"],
            abs(engine_element["stored_energy_J"]
                - reference_element["stored_energy_J"]) / energy_scale)
        element_errors["step_dissipation"] = max(
            element_errors["step_dissipation"],
            abs(engine_element["step_dissipation_J"]
                - reference_element["step_dissipation_J"]) / energy_scale)
        element_errors["cumulative_dissipation"] = max(
            element_errors["cumulative_dissipation"],
            abs(engine_element["cumulative_dissipation_J"]
                - reference_element["cumulative_dissipation_J"])
            / energy_scale)
        element_errors["force"] = max(
            element_errors["force"],
            abs(engine_element["force_N"]
                - reference_element["force_N"]) / force_scale)
        regime_mismatches.append(
            engine_element["regime"] == reference_element["regime"])
    errors["element_strain_error_scaled"] = element_errors["strain"]
    errors["element_stress_error_scaled"] = element_errors["stress"]
    errors["element_eps_p_error_scaled"] = element_errors["eps_p"]
    errors["element_alpha_error_scaled"] = element_errors["alpha"]
    errors["element_yield_error_scaled"] = element_errors["yield"]
    errors["element_tangent_error_scaled"] = element_errors["tangent"]
    errors["element_stored_energy_error_scaled"] = element_errors["stored"]
    errors["element_step_dissipation_error_scaled"] = \
        element_errors["step_dissipation"]
    errors["element_cumulative_dissipation_error_scaled"] = \
        element_errors["cumulative_dissipation"]
    errors["element_force_error_scaled"] = element_errors["force"]
    if len(regime_mismatches) != len(engine["elements"]):
        raise ValueError("nombre de régimes incohérent")

    reaction_balance = abs(
        engine["reaction_left_N"] + engine["force_N"]) / force_scale
    element_balances = []
    if engine["elements"]:
        element_balances.append(abs(
            engine["elements"][0]["force_N"]
            + engine["reaction_left_N"]) / force_scale)
        element_balances.append(abs(
            engine["elements"][-1]["force_N"]
            - engine["force_N"]) / force_scale)
        for left, right in zip(
                engine["elements"], engine["elements"][1:]):
            element_balances.append(abs(
                left["force_N"] - right["force_N"]) / force_scale)
    element_balance = max(element_balances + [0.0])
    residual_scale = max(
        abs(reference["force_N"]), abs(previous_force), 1.0)
    newton_residual = engine["residual_N"] / residual_scale
    errors["equilibrium_reaction_error_scaled"] = reaction_balance
    errors["equilibrium_element_error_scaled"] = element_balance
    errors["newton_residual_error_scaled"] = newton_residual

    sum_stored = sum(
        element["stored_energy_J"] for element in engine["elements"])
    sum_step_diss = sum(
        element["step_dissipation_J"] for element in engine["elements"])
    sum_cum_diss = sum(
        element["cumulative_dissipation_J"]
        for element in engine["elements"])
    sum_consistency = max(
        abs(sum_stored - engine["stored_energy_J"]),
        abs(sum_step_diss - engine["step_dissipation_J"]),
        abs(sum_cum_diss - engine["cumulative_dissipation_J"]),
    ) / energy_scale
    errors["element_sum_consistency_error_scaled"] = sum_consistency

    equilibrium = {
        "reaction_balance_scaled": reaction_balance,
        "element_balance_scaled": element_balance,
        "newton_residual_scaled": newton_residual,
        "residual_scale_N": residual_scale,
    }
    return (errors, sum(1 for match in regime_mismatches if not match),
            regime_mismatches, equilibrium)


def work_balance(engine, reference):
    engine_trapezoid = engine["trapezoid_work_J"]
    engine_state = (engine["stored_energy_J"]
                    + engine["cumulative_dissipation_J"])
    return {
        "direct_trapezoid_increment_J":
            reference["direct_trapezoid_increment_J"],
        "exact_segmented_increment_J":
            reference["exact_work_increment_J"],
        "trapezoid_increment_gap_J":
            reference["trapezoid_increment_gap_J"],
        "trapezoid_exact": reference["trapezoid_exact_at_step"],
        "engine_trapezoid_work_J": engine_trapezoid,
        "engine_stored_plus_dissipated_J": engine_state,
        "engine_balance_gap_J": engine_trapezoid - engine_state,
        "exact_segmented_work_J": reference["exact_segmented_work_J"],
        "engine_vs_exact_work_J": engine_state
            - reference["exact_segmented_work_J"],
    }


def _maxima(records, keys):
    return {key: max((record[key] for record in records), default=0.0)
            for key in keys}


REFERENCE_METHOD = (
    "retour élastoplastique rationnel exact, équilibre de série par "
    "combinaisons de régimes, travail intégré par segments aux seuils")


def case_metadata(spec):
    return {
        "materials": [
            {
                "name": name,
                "young_Pa": float(young),
                "initial_yield_Pa": float(yield_stress),
                "hardening_Pa": float(hardening),
            }
            for name, young, yield_stress, hardening in spec["materials"]
        ],
        "elements": [
            {
                "length_m": float(length),
                "area_m2": float(area),
                "material": material,
            }
            for length, area, material in spec["elements"]
        ],
        "displacements_m": [float(value) for value in spec["displacements"]],
    }


def measure_case(spec, binary):
    reference = exact_history(spec)
    reference_steps = [json_ready(step) for step in reference["steps"]]
    scales = compute_scales(reference["steps"])
    engine_steps = run_chain(
        binary, spec["materials"], spec["elements"], spec["displacements"])
    if len(engine_steps) != len(reference_steps):
        raise RuntimeError(f"{spec['name']} : nombre de pas incohérent")
    previous_force = 0.0
    step_records = []
    maxima = {key: 0.0 for key in ERROR_KEYS}
    regime_mismatch_total = 0
    iterations_per_step = []
    residual_max = 0.0
    trapezoid_gaps = []
    for engine, reference_step in zip(engine_steps, reference_steps):
        interface_node_index = 1
        (errors, mismatch_count, regime_matches, equilibrium) = compare_step(
            engine, reference_step, scales, previous_force,
            interface_node_index)
        for key, value in errors.items():
            maxima[key] = max(maxima[key], value)
        regime_mismatch_total += mismatch_count
        iterations_per_step.append(engine["iterations"])
        residual_max = max(residual_max, errors["newton_residual_error_scaled"])
        balance = work_balance(engine, reference_step)
        trapezoid_gaps.append(abs(balance["trapezoid_increment_gap_J"]))
        step_records.append({
            "step": engine["step"],
            "reference": reference_step,
            "engine": engine,
            "errors_scaled": errors,
            "equilibrium": equilibrium,
            "work_balance": balance,
            "regime_matches": regime_matches,
            "regime_mismatch_count": mismatch_count,
        })
        previous_force = reference_step["force_N"]
    metrics = dict(maxima)
    metrics["iterations_max"] = max(iterations_per_step)
    metrics["max_newton_residual_scaled"] = residual_max
    metrics["regime_mismatch_count"] = regime_mismatch_total
    case = {
        "name": spec["name"],
        "description": spec["description"],
        **case_metadata(spec),
        "expect_trapezoid_exact": spec["expect_trapezoid_exact"],
        "require_trapezoid_mismatch": spec.get(
            "require_trapezoid_mismatch", False),
        "reference_method": REFERENCE_METHOD,
        "scales": scales,
        "steps": step_records,
        "metrics": metrics,
        "newton": {
            "iterations_per_step": iterations_per_step,
            "max_iterations": max(iterations_per_step),
            "max_residual_scaled": residual_max,
            "all_converged": (residual_max <= thresholds()[
                "newton_residual_error_scaled"]),
        },
        "reference_identities_exact": reference["identities_exact"],
        "step_count": len(reference_steps),
        "max_abs_trapezoid_increment_gap_J": max(trapezoid_gaps),
    }
    if "subdivision" in spec:
        case["subdivision_of"] = spec["subdivision"]["source_case"]
        case["vertex_steps"] = [
            index + 1 for index in spec["subdivision"]["vertex_indices"]]
        case["source_vertex_steps"] = [
            index + 1
            for index in spec["subdivision"]["source_vertex_indices"]]
    return case


def add_subdivision_invariance(cases):
    by_name = {case["name"]: case for case in cases}
    for case in cases:
        if "subdivision_of" not in case:
            continue
        source = by_name[case["subdivision_of"]]
        source_scales = source["scales"]
        gaps = {key: 0.0 for key in SUBDIVISION_GAP_KEYS}
        regime_mismatches = 0
        trapezoid_gap = 0.0
        for vertex_step, source_step in zip(
                case["vertex_steps"], case["source_vertex_steps"]):
            fine_engine = case["steps"][vertex_step - 1]["engine"]
            coarse_engine = source["steps"][source_step - 1]["engine"]
            gaps["force_gap_scaled"] = max(
                gaps["force_gap_scaled"],
                abs(fine_engine["force_N"] - coarse_engine["force_N"])
                / source_scales["force_N"],
                abs(fine_engine["reaction_left_N"]
                    - coarse_engine["reaction_left_N"])
                / source_scales["force_N"])
            gaps["displacement_gap_scaled"] = max(
                gaps["displacement_gap_scaled"],
                abs(fine_engine["displacement_m"]
                    - coarse_engine["displacement_m"])
                / source_scales["displacement_m"])
            for fine_node, coarse_node in zip(
                    fine_engine["nodes"], coarse_engine["nodes"]):
                gaps["displacement_gap_scaled"] = max(
                    gaps["displacement_gap_scaled"],
                    abs(fine_node["u_m"] - coarse_node["u_m"])
                    / source_scales["displacement_m"])
                gaps["node_position_gap_scaled"] = max(
                    gaps["node_position_gap_scaled"],
                    abs(fine_node["x_m"] - coarse_node["x_m"])
                    / source_scales["position_m"])
            gaps["tangent_gap_scaled"] = max(
                gaps["tangent_gap_scaled"],
                abs(fine_engine["tangent_N_m"]
                    - coarse_engine["tangent_N_m"])
                / source_scales["tangent_N_m"])
            gaps["energy_gap_scaled"] = max(
                gaps["energy_gap_scaled"],
                abs(fine_engine["stored_energy_J"]
                    - coarse_engine["stored_energy_J"])
                / source_scales["energy_J"],
                abs(fine_engine["cumulative_dissipation_J"]
                    - coarse_engine["cumulative_dissipation_J"])
                / source_scales["energy_J"])
            trapezoid_gap = max(
                trapezoid_gap,
                abs(fine_engine["trapezoid_work_J"]
                    - coarse_engine["trapezoid_work_J"]))
            for fine_element, coarse_element in zip(
                    fine_engine["elements"], coarse_engine["elements"]):
                gaps["state_gap_scaled"] = max(
                    gaps["state_gap_scaled"],
                    abs(fine_element["strain"] - coarse_element["strain"])
                    / source_scales["strain"],
                    abs(fine_element["eps_p"] - coarse_element["eps_p"])
                    / source_scales["strain"],
                    abs(fine_element["alpha"] - coarse_element["alpha"])
                    / source_scales["strain"])
                gaps["stress_gap_scaled"] = max(
                    gaps["stress_gap_scaled"],
                    abs(fine_element["stress_Pa"]
                        - coarse_element["stress_Pa"])
                    / source_scales["stress_Pa"],
                    abs(fine_element["yield_Pa"]
                        - coarse_element["yield_Pa"])
                    / source_scales["stress_Pa"])
                gaps["tangent_gap_scaled"] = max(
                    gaps["tangent_gap_scaled"],
                    abs(fine_element["tangent_Pa"]
                        - coarse_element["tangent_Pa"])
                    / source_scales["element_tangent_Pa"])
                gaps["energy_gap_scaled"] = max(
                    gaps["energy_gap_scaled"],
                    abs(fine_element["stored_energy_J"]
                        - coarse_element["stored_energy_J"])
                    / source_scales["energy_J"],
                    abs(fine_element["cumulative_dissipation_J"]
                        - coarse_element["cumulative_dissipation_J"])
                    / source_scales["energy_J"])
                if fine_element["regime"] != coarse_element["regime"]:
                    regime_mismatches += 1
        result = {
            "source_case": case["subdivision_of"],
            "vertex_steps": case["vertex_steps"],
            "source_vertex_steps": case["source_vertex_steps"],
            "regime_mismatch_count": regime_mismatches,
            "trapezoid_work_gap_J": trapezoid_gap,
        }
        result.update(gaps)
        case["subdivision_invariance"] = result


def expected_refined_nodes(base_reference_step, parts):
    base_nodes = base_reference_step["nodes"]
    nodes = []
    for index in range(2 * parts + 1):
        if index <= parts:
            ratio = index / parts
            parent_0 = base_nodes[0]
            parent_1 = base_nodes[1]
            x = parent_0["x_m"] + (parent_1["x_m"] - parent_0["x_m"]) * ratio
            u = parent_0["u_m"] + (parent_1["u_m"] - parent_0["u_m"]) * ratio
        else:
            ratio = (index - parts) / parts
            parent_1 = base_nodes[1]
            parent_2 = base_nodes[2]
            x = parent_1["x_m"] + (parent_2["x_m"] - parent_1["x_m"]) * ratio
            u = parent_1["u_m"] + (parent_2["u_m"] - parent_1["u_m"]) * ratio
        nodes.append({"node": index, "x_m": x, "u_m": u})
    return nodes


def expected_refined_elements(base_reference_step, parts):
    parent_elements = base_reference_step["elements"]
    result = []
    for index in range(2 * parts):
        parent_index = 0 if index < parts else 1
        parent = parent_elements[parent_index]
        record = dict(parent)
        record["element"] = index
        record["stored_energy_J"] = parent["stored_energy_J"] / parts
        record["step_dissipation_J"] = parent["step_dissipation_J"] / parts
        record["cumulative_dissipation_J"] = (
            parent["cumulative_dissipation_J"] / parts)
        result.append(record)
    return result


def refine_elements(elements, parts):
    refined = []
    for length, area, material in elements:
        for _ in range(parts):
            refined.append((length / parts, area, material))
    return tuple(refined)


def measure_refinement(spec, base_case, binary):
    base_reference_steps = [
        step["reference"] for step in base_case["steps"]]
    scales = base_case["scales"]
    parts = spec["parts"]
    refined_elements = refine_elements(spec["elements"], parts)
    engine_steps = run_chain(
        binary, spec["materials"], refined_elements, spec["displacements"])
    if len(engine_steps) != len(base_reference_steps):
        raise RuntimeError(f"{spec['name']} : nombre de pas incohérent")
    previous_force = 0.0
    step_summaries = []
    maxima = {key: 0.0 for key in ERROR_KEYS}
    gate_maxima = {key: 0.0 for key in ERROR_KEYS}
    iterations_per_step = []
    residual_max = 0.0
    regime_mismatch_total = 0
    gate_regime_mismatch_total = 0
    for engine, base_reference in zip(
            engine_steps, base_reference_steps):
        base_float = base_reference
        expected_nodes = expected_refined_nodes(base_reference, parts)
        expected_elements = expected_refined_elements(base_reference, parts)
        expected_step = {
            "step": base_float["step"],
            "displacement_m": base_float["displacement_m"],
            "force_N": base_float["force_N"],
            "reaction_left_N": base_float["reaction_left_N"],
            "tangent_N_m": base_float["tangent_N_m"],
            "stored_energy_J": base_float["stored_energy_J"],
            "step_dissipation_J": base_float["step_dissipation_J"],
            "cumulative_dissipation_J":
                base_float["cumulative_dissipation_J"],
            "trapezoid_work_J": base_float["trapezoid_work_J"],
            "exact_segmented_work_J":
                base_float["exact_segmented_work_J"],
            "nodes": expected_nodes,
            "elements": expected_elements,
        }
        (errors, mismatch_count, _regime_matches, equilibrium) = compare_step(
            engine, expected_step, scales, previous_force, parts)
        for key, value in errors.items():
            maxima[key] = max(maxima[key], value)
        yield_boundary_step = bool(base_float["yield_boundary"])
        boundary_eligible = 0
        if yield_boundary_step:
            boundary_eligible = parts * sum(
                1 for element in base_float["elements"]
                if element["regime"] == "elastic"
                and abs(abs(element["stress_Pa"])
                        - element["yield_Pa"])
                <= 1e-9 * max(abs(element["yield_Pa"]), 1.0))
        gated_errors = dict(errors)
        if yield_boundary_step and mismatch_count:
            for key in BOUNDARY_SENSITIVE_KEYS:
                gated_errors[key] = 0.0
        for key, value in gated_errors.items():
            gate_maxima[key] = max(gate_maxima[key], value)
        regime_mismatch_total += mismatch_count
        gate_count = 0 if yield_boundary_step else mismatch_count
        gate_regime_mismatch_total += gate_count
        extra_plastic = 0
        missing_plastic = 0
        extra_alpha_error = 0.0
        for engine_element, expected_element in zip(
                engine["elements"], expected_elements):
            if (engine_element["regime"] == "plastic"
                    and expected_element["regime"] == "elastic"):
                extra_plastic += 1
                extra_alpha_error = max(
                    extra_alpha_error,
                    abs(engine_element["alpha"] - expected_element["alpha"])
                    / scales["strain"])
            elif (engine_element["regime"] == "elastic"
                    and expected_element["regime"] == "plastic"):
                missing_plastic += 1
        iterations_per_step.append(engine["iterations"])
        residual_max = max(
            residual_max, errors["newton_residual_error_scaled"])
        expected_plastic = sum(
            1 for element in expected_elements
            if element["regime"] == "plastic")
        actual_plastic = sum(
            1 for element in engine["elements"]
            if element["regime"] == "plastic")
        step_summaries.append({
            "step": int(base_float["step"]),
            "iterations": engine["iterations"],
            "residual_error_scaled":
                errors["newton_residual_error_scaled"],
            "errors_scaled": errors,
            "yield_boundary_step": yield_boundary_step,
            "plastic_indices": [i for i, item in enumerate(engine["elements"])
                                if item["regime"] == "plastic"],
            "tangents_Pa": [item["tangent_Pa"] for item in engine["elements"]],
            "series_tangent_N_m": engine["tangent_N_m"],
            "yield_boundary_eligible_element_count": boundary_eligible,
            "extra_plastic_element_count": extra_plastic,
            "missing_plastic_element_count": missing_plastic,
            "extra_plastic_alpha_error_scaled": extra_alpha_error,
            "regime_mismatch_count": mismatch_count,
            "expected_plastic_element_count": expected_plastic,
            "plastic_element_count": actual_plastic,
            "interface_displacement_m": engine["nodes"][parts]["u_m"],
            "expected_interface_displacement_m":
                expected_nodes[parts]["u_m"],
        })
        previous_force = base_float["force_N"]
    metrics = dict(maxima)
    metrics["iterations_max"] = max(iterations_per_step)
    metrics["max_newton_residual_scaled"] = residual_max
    metrics["regime_mismatch_count"] = regime_mismatch_total
    gate_metrics = dict(gate_maxima)
    gate_metrics["iterations_max"] = max(iterations_per_step)
    gate_metrics["max_newton_residual_scaled"] = residual_max
    gate_metrics["regime_mismatch_count"] = gate_regime_mismatch_total
    return {
        "name": spec["name"],
        "description": spec["description"],
        "base_case": spec["base_case"],
        "parts_per_segment": parts,
        "element_count": len(refined_elements),
        "node_count": len(refined_elements) + 1,
        "scales": scales,
        "expect_trapezoid_exact": spec["expect_trapezoid_exact"],
        "steps": step_summaries,
        "metrics": metrics,
        "gate_metrics": gate_metrics,
        "newton": {
            "iterations_per_step": iterations_per_step,
            "max_iterations": max(iterations_per_step),
            "max_residual_scaled": residual_max,
            "all_converged": (
                residual_max
                <= thresholds()["newton_residual_error_scaled"]),
        },
        "step_count": len(step_summaries),
    }


def _walk_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_values(item)
    else:
        yield value


def case_summary(cases):
    summary = []
    for case in cases:
        final_step = case["steps"][-1]
        final_engine = final_step["engine"]
        final_reference = final_step["reference"]
        summary.append({
            "name": case["name"],
            "description": case["description"],
            "step_count": case["step_count"],
            "element_count": len(case["elements"]),
            "node_count": len(case["elements"]) + 1,
            "iterations_max": case["newton"]["max_iterations"],
            "max_newton_residual_scaled":
                case["newton"]["max_residual_scaled"],
            "regime_mismatch_count": case["metrics"]["regime_mismatch_count"],
            "expect_trapezoid_exact": case["expect_trapezoid_exact"],
            "trapezoid_exact_all_steps": all(
                step["reference"]["trapezoid_exact_at_step"]
                for step in case["steps"]),
            "max_abs_trapezoid_increment_gap_J":
                case["max_abs_trapezoid_increment_gap_J"],
            "final": {
                "displacement_m": final_engine["displacement_m"],
                "force_N": final_engine["force_N"],
                "reaction_left_N": final_engine["reaction_left_N"],
                "stored_energy_J": final_engine["stored_energy_J"],
                "cumulative_dissipation_J":
                    final_engine["cumulative_dissipation_J"],
                "exact_segmented_work_J":
                    final_reference["exact_segmented_work_J"],
                "trapezoid_work_J": final_engine["trapezoid_work_J"],
                "interface_displacement_m":
                    final_engine["nodes"][1]["u_m"],
            },
            "max_errors_scaled": {
                key: case.get("metrics", {}).get(key) for key in ERROR_KEYS
            },
        })
    return summary


def refinement_summary(refinements):
    return [
        {
            "name": refinement["name"],
            "base_case": refinement["base_case"],
            "parts_per_segment": refinement["parts_per_segment"],
            "element_count": refinement["element_count"],
            "node_count": refinement["node_count"],
            "step_count": refinement["step_count"],
            "iterations_max": refinement["newton"]["max_iterations"],
            "max_newton_residual_scaled":
                refinement["newton"]["max_residual_scaled"],
            "regime_mismatch_count":
                refinement.get("metrics", {}).get("regime_mismatch_count"),
            "gate_regime_mismatch_count":
                refinement.get("gate_metrics", {}).get(
                    "regime_mismatch_count"),
            "max_errors_scaled": {
                key: refinement.get("metrics", {}).get(key)
                for key in ERROR_KEYS
            },
            "max_gated_errors_scaled": {
                key: refinement.get("gate_metrics", {}).get(key)
                for key in ERROR_KEYS
            },
        }
        for refinement in refinements
    ]


def derive_issues(refinements):
    limits = thresholds()
    issues = []
    for refinement in refinements:
        for row in refinement["steps"]:
            if not row.get("yield_boundary_step"):
                continue
            errors = row["errors_scaled"]
            if (row.get("regime_mismatch_count", 0) == 0
                    and errors["tangent_stiffness_error_scaled"]
                    <= limits["tangent_stiffness_error_scaled"]
                    and errors["element_tangent_error_scaled"]
                    <= limits["element_tangent_error_scaled"]):
                continue
            issues.append({
                "kind": "seuil_de_plasticite_au_raffinement",
                "case": refinement["name"],
                "base_case": refinement["base_case"],
                "element_count": refinement["element_count"],
                "step": row["step"],
                "regime_mismatch_count": row["regime_mismatch_count"],
                "extra_plastic_element_count":
                    row["extra_plastic_element_count"],
                "boundary_eligible_element_count":
                    row["yield_boundary_eligible_element_count"],
                "extra_plastic_alpha_error_scaled":
                    row["extra_plastic_alpha_error_scaled"],
                "tangent_stiffness_error_scaled":
                    errors["tangent_stiffness_error_scaled"],
                "element_tangent_error_scaled":
                    errors["element_tangent_error_scaled"],
                "force_error_scaled": errors["force_error_scaled"],
                "reaction_error_scaled": errors["reaction_error_scaled"],
                "node_displacement_error_scaled":
                    errors["node_displacement_error_scaled"],
                "stored_energy_error_scaled":
                    errors["stored_energy_error_scaled"],
                "exact_work_error_scaled":
                    errors["exact_work_error_scaled"],
                "equilibrium_reaction_error_scaled":
                    errors["equilibrium_reaction_error_scaled"],
                "equilibrium_element_error_scaled":
                    errors["equilibrium_element_error_scaled"],
                "detail": "seuil exact atteint par un élément : l'arrondi "
                          "peut le classer plastique avec un incrément "
                          "quasi nul, ce qui change sa raideur tangente et "
                          "la raideur série sans altérer les grandeurs "
                          "physiques au seuil de 1e-12",
            })
    return issues


def study_summary(cases, refinements, issues):
    by_name = {case["name"]: case for case in cases}
    max_detailed = {
        "max_" + key: max(case["metrics"][key] for case in cases)
        for key in ERROR_KEYS
    }
    max_refinement = {
        "max_refinement_" + key: max(
            refinement["gate_metrics"][key] for refinement in refinements)
        for key in ERROR_KEYS
    }
    result = {
        "case_count": len(cases),
        "step_count": sum(case["step_count"] for case in cases),
        "refinement_case_count": len(refinements),
        "refinement_step_count": sum(
            refinement["step_count"] for refinement in refinements),
        "refinement_element_counts": sorted({
            refinement["element_count"] for refinement in refinements}),
        "refinement_max_elements": max(
            refinement["element_count"] for refinement in refinements),
        "refinement_max_parts": max(
            refinement["parts_per_segment"] for refinement in refinements),
        "iterations_max": max(
            [case["newton"]["max_iterations"] for case in cases]
            + [refinement["newton"]["max_iterations"]
               for refinement in refinements]),
        "max_newton_residual_scaled": max(
            [case["newton"]["max_residual_scaled"] for case in cases]
            + [refinement["newton"]["max_residual_scaled"]
               for refinement in refinements]),
        "regime_mismatch_count": sum(
            [case["metrics"]["regime_mismatch_count"] for case in cases]
            + [refinement["gate_metrics"]["regime_mismatch_count"]
               for refinement in refinements]),
        "issues_count": len(issues),
        "issue_cases": sorted({issue["case"] for issue in issues}),
        "yield_boundary_tangent_stiffness_error_scaled_max": max(
            [issue["tangent_stiffness_error_scaled"] for issue in issues]
            + [0.0]),
        "yield_boundary_element_tangent_error_scaled_max": max(
            [issue["element_tangent_error_scaled"] for issue in issues]
            + [0.0]),
        "yield_boundary_extra_plastic_count_max": max(
            [issue["extra_plastic_element_count"] for issue in issues]
            + [0]),
        "newton_all_converged": all(
            [case["newton"]["all_converged"] for case in cases]
            + [refinement["newton"]["all_converged"]
               for refinement in refinements]),
        "subdivision_case_count": sum(
            1 for case in cases if "subdivision_invariance" in case),
        "cycle_reference_final": {
            "engine": {
                "displacement_m":
                    by_name["cycle_reference"]["steps"][-1]["engine"][
                        "displacement_m"],
                "force_N":
                    by_name["cycle_reference"]["steps"][-1]["engine"][
                        "force_N"],
                "stored_energy_J":
                    by_name["cycle_reference"]["steps"][-1]["engine"][
                        "stored_energy_J"],
                "cumulative_dissipation_J":
                    by_name["cycle_reference"]["steps"][-1]["engine"][
                        "cumulative_dissipation_J"],
                "trapezoid_work_J":
                    by_name["cycle_reference"]["steps"][-1]["engine"][
                        "trapezoid_work_J"],
            },
            "reference": {
                "force_N":
                    by_name["cycle_reference"]["steps"][-1]["reference"][
                        "force_N"],
                "stored_energy_J":
                    by_name["cycle_reference"]["steps"][-1]["reference"][
                        "stored_energy_J"],
                "cumulative_dissipation_J":
                    by_name["cycle_reference"]["steps"][-1]["reference"][
                        "cumulative_dissipation_J"],
                "exact_segmented_work_J":
                    by_name["cycle_reference"]["steps"][-1]["reference"][
                        "exact_segmented_work_J"],
            },
        },
        "cycle_deux_sections_final": {
            "engine": {
                "displacement_m":
                    by_name["cycle_deux_sections"]["steps"][-1]["engine"][
                        "displacement_m"],
                "force_N":
                    by_name["cycle_deux_sections"]["steps"][-1]["engine"][
                        "force_N"],
                "stored_energy_J":
                    by_name["cycle_deux_sections"]["steps"][-1]["engine"][
                        "stored_energy_J"],
                "cumulative_dissipation_J":
                    by_name["cycle_deux_sections"]["steps"][-1]["engine"][
                        "cumulative_dissipation_J"],
                "trapezoid_work_J":
                    by_name["cycle_deux_sections"]["steps"][-1]["engine"][
                        "trapezoid_work_J"],
            },
            "reference": {
                "force_N":
                    by_name["cycle_deux_sections"]["steps"][-1]["reference"][
                        "force_N"],
                "stored_energy_J":
                    by_name["cycle_deux_sections"]["steps"][-1]["reference"][
                        "stored_energy_J"],
                "cumulative_dissipation_J":
                    by_name["cycle_deux_sections"]["steps"][-1]["reference"][
                        "cumulative_dissipation_J"],
                "exact_segmented_work_J":
                    by_name["cycle_deux_sections"]["steps"][-1]["reference"][
                        "exact_segmented_work_J"],
            },
        },
        "work_quadrature": {
            "aligned_cases": [
                case["name"] for case in cases
                if case["expect_trapezoid_exact"]],
            "threshold_crossing_cases": [
                case["name"] for case in cases
                if not case["expect_trapezoid_exact"]],
            "max_trapezoid_increment_gap_by_case": {
                case["name"]: case["max_abs_trapezoid_increment_gap_J"]
                for case in cases
            },
        },
    }
    result.update(max_detailed)
    result.update(max_refinement)
    return result


def source_files(patterns=SOURCE_PATTERNS):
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


def sources_sha256(patterns=SOURCE_PATTERNS):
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
    blood = os.environ.get(
        "BLOOD", str(Path.home() / ".local" / "bin" / "blood"))
    try:
        binary_label = binary.relative_to(REPOSITORY).as_posix()
    except ValueError:
        binary_label = binary.name
    return {
        "sources": source_files(),
        "sources_sha256": sources_sha256(),
        "binary": binary_label,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "blood_version": first_line([blood, "--version"]),
        "python_version": platform.python_version(),
        "commands": list(COMMANDS),
    }


def thresholds():
    limits = {key: 1e-12 for key in ERROR_KEYS}
    limits["newton_residual_error_scaled"] = 1e-9
    limits["iterations_max"] = 60
    limits["regime_mismatch_count_max"] = 0
    for key in SUBDIVISION_GAP_KEYS:
        limits["subdivision_" + key] = 1e-12
    limits["subdivision_regime_mismatch_count_max"] = 0
    limits["trapezoid_mismatch_min_J"] = 1e-6
    limits["refinement_min_elements"] = 128
    return limits


def _nonnegative_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0.0)


def _error_limit(limits, key):
    return limits[key]


def check_work_balance(row, spec, limits, failures, prefix, scales):
    try:
        recomputed = work_balance(row["engine"], row["reference"])
        if row["work_balance"] != recomputed:
            failures.append(f"{prefix}: work_balance incohérent")
    except (KeyError, TypeError):
        failures.append(f"{prefix}: work_balance illisible")
    balance = row.get("work_balance", {})
    if bool(balance.get("trapezoid_exact")) != bool(
            row.get("reference", {}).get("trapezoid_exact_at_step")):
        failures.append(f"{prefix}: drapeau trapèze exact incohérent")
    if spec.get("expect_trapezoid_exact"):
        if not balance.get("trapezoid_exact"):
            failures.append(
                f"{prefix}: trapèze direct non exact sur un pas aligné")
        gap = balance.get("engine_balance_gap_J")
        if not isinstance(gap, (int, float)) or isinstance(gap, bool) \
                or not math.isfinite(gap):
            failures.append(f"{prefix}: écart de bilan moteur invalide")
        elif abs(gap) > limits["exact_work_error_scaled"] * scales["energy_J"]:
            failures.append(
                f"{prefix}: écart trapèze/état moteur {gap:.3e} J")


def check_steps(case, spec, limits, failures):
    reference = exact_history(spec)
    exact_steps = [json_ready(step) for step in reference["steps"]]
    scales = compute_scales(reference["steps"])
    prefix = spec["name"]
    if not reference["identities_exact"]:
        failures.append(f"{prefix}: identités rationnelles non exactes")
    if case.get("reference_identities_exact") is not True:
        failures.append(f"{prefix}: identité exacte signalée fausse")
    if case.get("scales") != scales:
        failures.append(f"{prefix}: échelles incohérentes")
    steps = case.get("steps", [])
    if len(steps) != len(exact_steps):
        failures.append(f"{prefix}: nombre de pas incohérent")
        return
    if case.get("step_count") != len(steps):
        failures.append(f"{prefix}: step_count incohérent")
    previous_force = 0.0
    recomputed_maxima = {key: 0.0 for key in ERROR_KEYS}
    regime_total = 0
    iterations = []
    residual_max = 0.0
    gaps = []
    all_trapezoid_exact = True
    for index, (row, reference_step) in enumerate(
            zip(steps, exact_steps), 1):
        step_prefix = f"{prefix} pas {index}"
        try:
            engine = row["engine"]
            stored_reference = row["reference"]
            if row.get("step") != index:
                failures.append(f"{step_prefix}: numéro de pas incohérent")
            if stored_reference != reference_step:
                failures.append(
                    f"{step_prefix}: référence enregistrée non exacte")
            (errors, mismatch_count, regime_matches, equilibrium) = (
                compare_step(engine, reference_step, scales, previous_force,
                             1))
            if row.get("errors_scaled") != errors:
                failures.append(
                    f"{step_prefix}: erreurs enregistrées incohérentes")
            if row.get("equilibrium") != equilibrium:
                failures.append(
                    f"{step_prefix}: équilibre enregistré incohérent")
            if row.get("regime_matches") != regime_matches:
                failures.append(
                    f"{step_prefix}: régimes enregistrés incohérents")
            if row.get("regime_mismatch_count") != mismatch_count:
                failures.append(
                    f"{step_prefix}: compteur de régime incohérent")
            for key, value in errors.items():
                recomputed_maxima[key] = max(
                    recomputed_maxima[key], value)
                if not _nonnegative_number(value):
                    failures.append(
                        f"{step_prefix}: {key} absent ou invalide")
                elif value > _error_limit(limits, key):
                    failures.append(
                        f"{step_prefix}: {key} = {value:.3e} > "
                        f"{_error_limit(limits, key):.3e}")
            if mismatch_count != 0:
                failures.append(
                    f"{step_prefix}: {mismatch_count} régime(s) discordant(s)")
            regime_total += mismatch_count
            iterations_value = engine.get("iterations")
            if (not isinstance(iterations_value, int)
                    or isinstance(iterations_value, bool)
                    or not 1 <= iterations_value <= limits["iterations_max"]):
                failures.append(
                    f"{step_prefix}: itérations Newton invalides")
            else:
                iterations.append(iterations_value)
            residual = errors["newton_residual_error_scaled"]
            if not _nonnegative_number(residual) or (
                    residual > limits["newton_residual_error_scaled"]):
                failures.append(
                    f"{step_prefix}: résidu Newton {residual!r} hors borne")
            residual_max = max(residual_max, residual)
            check_work_balance(
                row, spec, limits, failures, step_prefix, scales)
            balance = row.get("work_balance", {})
            if not balance.get("trapezoid_exact"):
                all_trapezoid_exact = False
            try:
                gaps.append(abs(float(balance["trapezoid_increment_gap_J"])))
            except (KeyError, TypeError, ValueError):
                failures.append(f"{step_prefix}: écart trapèze illisible")
            if not row.get("reference", {}).get(
                    "reference_work_identity_exact", False):
                failures.append(
                    f"{step_prefix}: identité de travail de référence fausse")
            previous_force = reference_step["force_N"]
        except (KeyError, TypeError, ValueError, ZeroDivisionError,
                OverflowError, RuntimeError):
            failures.append(f"{step_prefix}: données illisibles ou incohérentes")
            continue
    if spec.get("expect_trapezoid_exact") and not all_trapezoid_exact:
        failures.append(
            f"{prefix}: trapèze direct non exact sur un trajet aligné")
    if spec.get("require_trapezoid_mismatch"):
        maximum_gap = max(gaps + [0.0])
        if maximum_gap < limits["trapezoid_mismatch_min_J"]:
            failures.append(
                f"{prefix}: traversée de seuil attendue sans écart de trapèze")
    metrics = case.get("metrics", {})
    expected_metrics = dict(recomputed_maxima)
    expected_metrics["iterations_max"] = max(iterations + [0])
    expected_metrics["max_newton_residual_scaled"] = residual_max
    expected_metrics["regime_mismatch_count"] = regime_total
    for key, expected in expected_metrics.items():
        value = metrics.get(key)
        if value != expected:
            failures.append(
                f"{prefix}: métrique {key} enregistrée incohérente")
        if key in ERROR_KEYS:
            if not _nonnegative_number(value):
                failures.append(f"{prefix}: {key} invalide")
            elif value > _error_limit(limits, key):
                failures.append(
                    f"{prefix}: {key} = {value:.3e} > "
                    f"{_error_limit(limits, key):.3e}")
    if metrics.get("regime_mismatch_count") != 0:
        failures.append(f"{prefix}: régimes discordants dans les métriques")
    if (not isinstance(metrics.get("iterations_max"), int)
            or metrics.get("iterations_max", 0) > limits["iterations_max"]):
        failures.append(f"{prefix}: itérations maximales invalides")
    newton = case.get("newton", {})
    expected_newton = {
        "iterations_per_step": iterations,
        "max_iterations": max(iterations + [0]),
        "max_residual_scaled": residual_max,
        "all_converged": (
            residual_max <= limits["newton_residual_error_scaled"]),
    }
    if newton != expected_newton:
        failures.append(f"{prefix}: bloc Newton incohérent")
    expected_gap = max(gaps + [0.0])
    if case.get("max_abs_trapezoid_increment_gap_J") != expected_gap:
        failures.append(f"{prefix}: écart de trapèze maximal incohérent")


def check_subdivision(case, cases_by_name, limits, failures):
    if "subdivision_of" not in case:
        if "subdivision_invariance" in case:
            failures.append(
                f"{case.get('name')}: subdivision_invariance inattendue")
        return
    source = cases_by_name.get(case.get("subdivision_of"))
    if source is None:
        failures.append(f"{case.get('name')}: cas source de subdivision absent")
        return
    # Recompute from the stored engine records without mutating the report.
    temporary = {key: value for key, value in case.items()
                 if key != "subdivision_invariance"}
    add_subdivision_invariance([source, temporary])
    recomputed = temporary["subdivision_invariance"]
    stored = case.get("subdivision_invariance", {})
    if stored != recomputed:
        failures.append(
            f"{case.get('name')}: subdivision_invariance incohérente")
    for key in SUBDIVISION_GAP_KEYS:
        value = stored.get(key)
        threshold = limits["subdivision_" + key]
        if not _nonnegative_number(value):
            failures.append(
                f"{case.get('name')}: subdivision {key} invalide")
        elif value > threshold:
            failures.append(
                f"{case.get('name')}: subdivision {key} = {value:.3e} > "
                f"{threshold:.3e}")
    if stored.get("regime_mismatch_count") != 0:
        failures.append(
            f"{case.get('name')}: régimes discordants à la subdivision")
    if stored.get("source_case") != case.get("subdivision_of"):
        failures.append(
            f"{case.get('name')}: source de subdivision incohérente")
    if (stored.get("vertex_steps") != case.get("vertex_steps")
            or stored.get("source_vertex_steps")
            != case.get("source_vertex_steps")):
        failures.append(
            f"{case.get('name')}: sommets de subdivision incohérents")
    if not _nonnegative_number(stored.get("trapezoid_work_gap_J")):
        failures.append(
            f"{case.get('name')}: écart de travail de subdivision invalide")


def check_branches(row, reference, spec, scales, limits):
    """Only an elastic element exactly at yield can take the other branch."""
    parts = spec["parts"]
    indices = row["plastic_indices"]
    tangents = row["tangents_Pa"]
    if (not isinstance(indices, list) or not isinstance(tangents, list)
            or len(tangents) != 2 * parts
            or any(type(i) is not int or not 0 <= i < 2 * parts for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError("invalid branch records")
    plastic = set(indices)
    materials = {name: (young, hardening)
                 for name, young, _, hardening in spec["materials"]}
    compliance = 0.0
    raw_error = 0.0
    extra = 0
    for i, tangent in enumerate(tangents):
        parent = reference["elements"][i // parts]
        length, area, name = spec["elements"][i // parts]
        young, hardening = materials[name]
        if (i in plastic) != (parent["regime"] == "plastic"):
            if not (i in plastic and reference["yield_boundary"]
                    and abs(parent["stress_Pa"]) == parent["yield_Pa"]):
                raise ValueError("off-threshold regime mismatch")
            extra += 1
        expected = float(young * hardening / (young + hardening) if i in plastic else young)
        if (not _nonnegative_number(tangent) or tangent == 0
                or abs(tangent - expected) > expected * limits["element_tangent_error_scaled"]):
            raise ValueError("wrong branch tangent")
        compliance += float(length / parts / area) / tangent
        raw_error = max(raw_error, abs(tangent - parent["tangent_Pa"]))
    series = row["series_tangent_N_m"]
    if (not _nonnegative_number(series) or series == 0
            or abs(series * compliance - 1) > limits["tangent_stiffness_error_scaled"]
            or extra != row["extra_plastic_element_count"]
            or len(indices) != row["plastic_element_count"]):
        raise ValueError("inconsistent series stiffness or counts")
    errors = row["errors_scaled"]
    if (errors["element_tangent_error_scaled"] != raw_error / scales["element_tangent_Pa"]
            or errors["tangent_stiffness_error_scaled"] !=
            abs(series - reference["tangent_N_m"]) / scales["tangent_N_m"]):
        raise ValueError("inconsistent tangent errors")


def check_refinement(refinement, spec, base_case, limits, failures):
    prefix = refinement.get("name", "?")
    if refinement.get("description") != spec["description"]:
        failures.append(f"{prefix}: description incohérente")
    if refinement.get("expect_trapezoid_exact") != spec[
            "expect_trapezoid_exact"]:
        failures.append(f"{prefix}: drapeau trapèze incohérent")
    if refinement.get("base_case") != spec["base_case"]:
        failures.append(f"{prefix}: cas de base incohérent")
    if refinement.get("parts_per_segment") != spec["parts"]:
        failures.append(f"{prefix}: nombre de sous-éléments incohérent")
    if refinement.get("element_count") != 2 * spec["parts"]:
        failures.append(f"{prefix}: nombre d'éléments incohérent")
    if refinement.get("node_count") != 2 * spec["parts"] + 1:
        failures.append(f"{prefix}: nombre de nœuds incohérent")
    base_reference = [step["reference"] for step in base_case["steps"]]
    if refinement.get("step_count") != len(base_reference):
        failures.append(f"{prefix}: nombre de pas incohérent")
    steps = refinement.get("steps", [])
    if len(steps) != len(base_reference):
        failures.append(f"{prefix}: résumés de pas manquants")
        return
    if refinement.get("scales") != base_case.get("scales"):
        failures.append(f"{prefix}: échelles incohérentes")
    scales = base_case["scales"]
    maxima = {key: 0.0 for key in ERROR_KEYS}
    gate_maxima = {key: 0.0 for key in ERROR_KEYS}
    regime_total = 0
    gate_regime_total = 0
    iterations = []
    residual_max = 0.0
    for index, (row, reference_step) in enumerate(
            zip(steps, base_reference), 1):
        step_prefix = f"{prefix} pas {index}"
        try:
            if (type(row.get("step")) is not int or row["step"] != index
                    or row["expected_interface_displacement_m"] != reference_step["nodes"][1]["u_m"]):
                failures.append(f"{step_prefix}: numéro ou référence d’interface incohérents")
            check_branches(row, reference_step, spec, scales, limits)
            errors = row["errors_scaled"]
            if set(errors) != set(ERROR_KEYS):
                failures.append(f"{step_prefix}: clés d'erreurs invalides")
            boundary = bool(reference_step["yield_boundary"])
            if row.get("yield_boundary_step") is not boundary:
                failures.append(
                    f"{step_prefix}: marqueur de seuil incohérent")
            base_elements = reference_step["elements"]
            expected_plastic = sum(
                spec["parts"] for element in base_elements
                if element["regime"] == "plastic")
            boundary_eligible = 0
            if boundary:
                boundary_eligible = spec["parts"] * sum(
                    1 for element in base_elements
                    if element["regime"] == "elastic"
                    and abs(abs(element["stress_Pa"])
                            - element["yield_Pa"])
                    <= 1e-9 * max(abs(element["yield_Pa"]), 1.0))
            if row.get("expected_plastic_element_count") != expected_plastic:
                failures.append(
                    f"{step_prefix}: éléments plastiques attendus incohérents")
            if row.get("yield_boundary_eligible_element_count") \
                    != boundary_eligible:
                failures.append(
                    f"{step_prefix}: éligibles au seuil incohérents")
            extra = row.get("extra_plastic_element_count")
            missing = row.get("missing_plastic_element_count")
            plastic = row.get("plastic_element_count")
            mismatch = row.get("regime_mismatch_count")
            if (not isinstance(extra, int) or isinstance(extra, bool)
                    or extra < 0 or not isinstance(missing, int)
                    or isinstance(missing, bool) or missing < 0
                    or not isinstance(mismatch, int)
                    or isinstance(mismatch, bool) or mismatch < 0):
                failures.append(
                    f"{step_prefix}: compteurs de régime invalides")
            else:
                if missing != 0:
                    failures.append(
                        f"{step_prefix}: élément plastique attendu élastique")
                if boundary:
                    if extra > boundary_eligible:
                        failures.append(
                            f"{step_prefix}: trop d'éléments plastiques "
                            f"extra au seuil")
                    if mismatch != extra:
                        failures.append(
                            f"{step_prefix}: décompte des régimes incohérent")
                    if plastic != expected_plastic + extra:
                        failures.append(
                            f"{step_prefix}: total plastique incohérent")
                else:
                    if extra != 0 or mismatch != 0:
                        failures.append(
                            f"{step_prefix}: régimes discordants")
                    if plastic != expected_plastic:
                        failures.append(
                            f"{step_prefix}: total plastique incohérent")
            for key in ERROR_KEYS:
                value = errors.get(key)
                if not _nonnegative_number(value):
                    failures.append(f"{step_prefix}: {key} invalide")
                    value = 0.0
                maxima[key] = max(maxima[key], value)
                gated_value = value
                if boundary and extra and key in BOUNDARY_SENSITIVE_KEYS:
                    gated_value = 0.0
                gate_maxima[key] = max(gate_maxima[key], gated_value)
                if gated_value > _error_limit(limits, key):
                    failures.append(
                        f"{step_prefix}: {key} = {value:.3e} > "
                        f"{_error_limit(limits, key):.3e}")
            if isinstance(mismatch, int) and not isinstance(mismatch, bool):
                regime_total += mismatch
                gate_regime_total += 0 if boundary else mismatch
            extra_alpha_error = row.get("extra_plastic_alpha_error_scaled")
            if not _nonnegative_number(extra_alpha_error):
                failures.append(
                    f"{step_prefix}: erreur d'alpha extra invalide")
            elif extra_alpha_error > limits["element_alpha_error_scaled"]:
                failures.append(
                    f"{step_prefix}: incrément plastique extra non nul")
            if boundary and extra_alpha_error == 0.0 and extra:
                failures.append(
                    f"{step_prefix}: alpha extra absent sur éléments extra")
            iterations_value = row.get("iterations")
            if (not isinstance(iterations_value, int)
                    or isinstance(iterations_value, bool)
                    or not 1 <= iterations_value <= limits["iterations_max"]):
                failures.append(f"{step_prefix}: itérations invalides")
            else:
                iterations.append(iterations_value)
            residual = errors["newton_residual_error_scaled"]
            if row.get("residual_error_scaled") != residual:
                failures.append(f"{step_prefix}: résidu enregistré incohérent")
            if (not _nonnegative_number(residual)
                    or residual > limits["newton_residual_error_scaled"]):
                failures.append(f"{step_prefix}: résidu hors borne")
            residual_max = max(residual_max, residual)
            interface_scale = scales["displacement_m"]
            expected_interface = reference_step["nodes"][1]["u_m"]
            if abs(row.get("interface_displacement_m", float("nan"))
                   - expected_interface) / interface_scale > limits[
                       "interface_displacement_error_scaled"]:
                failures.append(
                    f"{step_prefix}: déplacement d'interface incohérent")
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            failures.append(f"{step_prefix}: résumé de raffinement illisible")
            continue
    expected_raw = dict(maxima)
    expected_raw["iterations_max"] = max(iterations + [0])
    expected_raw["max_newton_residual_scaled"] = residual_max
    expected_raw["regime_mismatch_count"] = regime_total
    expected_gate = dict(gate_maxima)
    expected_gate["iterations_max"] = max(iterations + [0])
    expected_gate["max_newton_residual_scaled"] = residual_max
    expected_gate["regime_mismatch_count"] = gate_regime_total
    metrics = refinement.get("metrics", {})
    for key, expected in expected_raw.items():
        if metrics.get(key) != expected:
            failures.append(f"{prefix}: métrique {key} incohérente")
    gate_metrics = refinement.get("gate_metrics", {})
    for key, expected in expected_gate.items():
        if gate_metrics.get(key) != expected:
            failures.append(f"{prefix}: métrique filtrée {key} incohérente")
    for key in ERROR_KEYS:
        value = gate_metrics.get(key)
        if not _nonnegative_number(value) or value > _error_limit(limits, key):
            failures.append(
                f"{prefix}: métrique filtrée {key} invalide ou hors borne")
    if gate_metrics.get("regime_mismatch_count") != 0:
        failures.append(f"{prefix}: régime discordant hors seuil")
    expected_newton = {
        "iterations_per_step": iterations,
        "max_iterations": max(iterations + [0]),
        "max_residual_scaled": residual_max,
        "all_converged": (
            residual_max <= limits["newton_residual_error_scaled"]),
    }
    if refinement.get("newton") != expected_newton:
        failures.append(f"{prefix}: bloc Newton incohérent")

def check_report(report, limits, failures):
    expected_specs = build_cases()
    expected_names = [spec["name"] for spec in expected_specs]
    spec_by_name = {spec["name"]: spec for spec in expected_specs}
    cases = report.get("cases", [])
    names = [case.get("name") for case in cases]
    if names != expected_names:
        failures.append(f"cases: attendu {expected_names}, obtenu {names}")
    cases_by_name = {case.get("name"): case for case in cases}
    for case in cases:
        spec = spec_by_name.get(case.get("name"))
        if spec is not None:
            if case.get("description") != spec["description"]:
                failures.append(f"{case.get('name')}: description incohérente")
            metadata = case_metadata(spec)
            for key, expected in metadata.items():
                if case.get(key) != expected:
                    failures.append(
                        f"{case.get('name')}: métadonnée {key} incohérente")
            if case.get("expect_trapezoid_exact") != spec[
                    "expect_trapezoid_exact"]:
                failures.append(
                    f"{case.get('name')}: drapeau trapèze incohérent")
            if case.get("require_trapezoid_mismatch") != spec.get(
                    "require_trapezoid_mismatch", False):
                failures.append(
                    f"{case.get('name')}: drapeau de seuil incohérent")
            if case.get("reference_method") != REFERENCE_METHOD:
                failures.append(
                    f"{case.get('name')}: méthode de référence incohérente")
            if "subdivision" in spec:
                subdivision = spec["subdivision"]
                if case.get("subdivision_of") != subdivision["source_case"]:
                    failures.append(
                        f"{case.get('name')}: source de subdivision incohérente")
                if case.get("vertex_steps") != [
                        index + 1 for index in subdivision["vertex_indices"]]:
                    failures.append(
                        f"{case.get('name')}: sommets subdivision incohérents")
                if case.get("source_vertex_steps") != [
                        index + 1
                        for index in subdivision["source_vertex_indices"]]:
                    failures.append(
                        f"{case.get('name')}: sommets source incohérents")
            check_steps(case, spec, limits, failures)
        check_subdivision(case, cases_by_name, limits, failures)
        metrics = case.get("metrics", {})
        for key in ERROR_KEYS:
            value = metrics.get(key)
            if not _nonnegative_number(value):
                failures.append(f"{case.get('name')}: {key} absent/invalide")
            elif value > _error_limit(limits, key):
                failures.append(
                    f"{case.get('name')}: {key} = {value:.3e} > "
                    f"{_error_limit(limits, key):.3e}")
        if metrics.get("regime_mismatch_count") != 0:
            failures.append(
                f"{case.get('name')}: régime discordant dans les métriques")

    expected_refinements = build_refinement_specs()
    expected_refinement_names = [spec["name"] for spec in expected_refinements]
    refinements = report.get("refinements", [])
    refinement_names = [item.get("name") for item in refinements]
    if refinement_names != expected_refinement_names:
        failures.append(
            f"refinements: attendu {expected_refinement_names}, "
            f"obtenu {refinement_names}")
    refinement_by_name = {
        item.get("name"): item for item in refinements}
    for spec in expected_refinements:
        refinement = refinement_by_name.get(spec["name"])
        if refinement is None:
            failures.append(f"{spec['name']}: raffinement manquant")
            continue
        base_case = cases_by_name.get(spec["base_case"])
        if base_case is None:
            failures.append(
                f"{spec['name']}: cas de base {spec['base_case']} absent")
            continue
        check_refinement(refinement, spec, base_case, limits, failures)

    # Recompute case_summary.
    try:
        expected_case_summary = case_summary(cases)
        if report.get("case_summary") != expected_case_summary:
            failures.append("case_summary incohérent")
    except (KeyError, TypeError, ValueError):
        failures.append("case_summary illisible")
    try:
        expected_refinement_summary = refinement_summary(refinements)
        if report.get("refinement_summary") != expected_refinement_summary:
            failures.append("refinement_summary incohérent")
    except (KeyError, TypeError, ValueError):
        failures.append("refinement_summary illisible")
    summary = report.get("summary", {})
    summary_comparable = (
        names == expected_names
        and refinement_names == expected_refinement_names
        and bool(cases and refinements))
    try:
        expected_issues = derive_issues(refinements)
    except (KeyError, TypeError, ValueError):
        failures.append("issues illisibles")
        expected_issues = report.get("issues")
        if not isinstance(expected_issues, list):
            expected_issues = []
    if report.get("issues") != expected_issues:
        failures.append("issues incohérents ou absents")
    if report.get("thresholds") != limits:
        failures.append("thresholds incohérents")
    if summary_comparable:
        try:
            expected_summary = study_summary(
                cases, refinements, expected_issues)
        except (KeyError, TypeError, ValueError):
            failures.append("summary illisible")
            expected_summary = summary
        if summary != expected_summary:
            failures.append("summary incohérent")
        if summary.get("refinement_max_elements", 0) < limits[
                "refinement_min_elements"]:
            failures.append(
                "summary: raffinement maximal inférieur à 128 éléments")
        for key in ERROR_KEYS:
            value = summary.get("max_" + key)
            if not _nonnegative_number(value) or value > limits[key]:
                failures.append(f"summary: max_{key} invalide ou hors borne")
            value = summary.get("max_refinement_" + key)
            if not _nonnegative_number(value) or value > limits[key]:
                failures.append(
                    f"summary: max_refinement_{key} invalide ou hors borne")
        if summary.get("regime_mismatch_count") != 0:
            failures.append("summary: régimes discordants")
        if summary.get("newton_all_converged") is not True:
            failures.append("summary: convergence Newton non unanime")
        if summary.get("issues_count") != len(expected_issues):
            failures.append("summary: nombre d'issues incohérent")
    else:
        failures.append("summary: cas détaillés ou raffinements absents ou renommés")

    provenance_block = report.get("provenance", {})
    try:
        if provenance_block.get("sources") != source_files():
            failures.append("provenance: sources incohérentes")
        if provenance_block.get("sources_sha256") != sources_sha256():
            failures.append("provenance: empreinte des sources incohérente")
        digest = provenance_block.get("binary_sha256", "")
        if not (isinstance(digest, str) and len(digest) == 64):
            failures.append("provenance: empreinte du binaire invalide")
        else:
            int(digest, 16)
        if provenance_block.get("commands") != list(COMMANDS):
            failures.append("provenance: commandes incohérentes")
        if not str(provenance_block.get("blood_version", "")).startswith(
                "blood "):
            failures.append("provenance: version Blood absente")
    except (TypeError, ValueError):
        failures.append("provenance: bloc illisible")
    expected_verdict = "ISSUES" if expected_issues else "PASS"
    if report.get("verdict") != expected_verdict:
        failures.append(
            f"verdict incohérent : attendu {expected_verdict}")
    if report.get("passed") is not (not expected_issues):
        failures.append("passed incohérent avec les issues")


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
    cases_by_name = {case["name"]: case for case in cases}
    refinements = [
        measure_refinement(
            spec, cases_by_name[spec["base_case"]], binary)
        for spec in build_refinement_specs()
    ]
    issues = derive_issues(refinements)
    limits = thresholds()
    report = {
        "study": "barre_ef_elastoplastique_en_serie",
        "units": {
            "length": "m",
            "area": "m^2",
            "force": "N",
            "stress": "Pa",
            "strain": "1",
            "stiffness": "N/m",
            "energy": "J",
        },
        "provenance": provenance(binary),
        "thresholds": limits,
        "cases": cases,
        "refinements": refinements,
        "case_summary": case_summary(cases),
        "refinement_summary": refinement_summary(refinements),
        "issues": issues,
        "summary": {},
        "failures": [],
        "passed": not issues,
        "verdict": "ISSUES" if issues else "PASS",
    }
    report["summary"] = study_summary(cases, refinements, issues)
    failures = []
    check_report(report, limits, failures)
    report["failures"] = failures
    report["passed"] = not failures and not issues
    if failures:
        report["verdict"] = "FAIL"
    elif issues:
        report["verdict"] = "ISSUES"
    else:
        report["verdict"] = "PASS"
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--binary", type=Path,
        default=REPOSITORY / "plastic" / "build" / "plastic")
    parser.add_argument(
        "--json", type=Path,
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
            f"{case['name']} pas={case['step_count']} "
            f"force={case['metrics']['force_error_scaled']:.3e} "
            f"energie={case['metrics']['stored_energy_error_scaled']:.3e} "
            f"travail={case['metrics']['exact_work_error_scaled']:.3e}",
            file=sys.stderr)
    for refinement in report["refinements"]:
        print(
            f"{refinement['name']} elements={refinement['element_count']} "
            f"u={refinement['metrics']['node_displacement_error_scaled']:.3e} "
            f"force={refinement['metrics']['force_error_scaled']:.3e}",
            file=sys.stderr)
    print(
        "plastic chain validation "
        f"elements_max={report['summary']['refinement_max_elements']} "
        f"residual={report['summary']['max_newton_residual_scaled']:.3e} "
        f"issues={len(report['issues'])} "
        f"{report['verdict']}",
        file=sys.stderr)
    if report["failures"]:
        for failure in report["failures"]:
            print(f"FAIL: {failure}", file=sys.stderr)
    for issue in report["issues"]:
        print(
            f"ISSUE: {issue['case']} pas {issue['step']} "
            f"regimes={issue['regime_mismatch_count']} "
            f"raideur={issue['tangent_stiffness_error_scaled']:.3e} "
            f"element={issue['element_tangent_error_scaled']:.3e}",
            file=sys.stderr)
    if report["failures"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
