#!/usr/bin/env python3
"""Bilayer thermoelastic plane-stress T3 validation with real solvers.

The two-layer strip is documented in README.md. A 0.4 m x 0.2 m plate
has two horizontal 0.1 m layers, a steady temperature field from 100 degC at
the bottom to 20 degC at the top (reference 20 degC), and self-equilibrated
analytical end tractions.  The plate is free to expand except for the three
rigid-body constraints ux = uy = 0 at (0, 0) and uy = uy_exact at (L, 0).

The thermal and mechanical models share one mesh, one CellGroup per layer and
the same Material objects.  Both solvers are the real Blood binaries, run in
PCG and LDLt.  The analytical reference comes from the independent oracle
``plane/validation/thermoelastic/oracles.py``.  Standard library only.

    make -C plane plane && make -C thermal thermal
    python3 -I plane/validation/bilayer/measure.py \
        --json plane/validation/bilayer/results.new.json
"""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(REPOSITORY / "python"))
sys.path.insert(0, str(REPOSITORY / "plane" / "validation" / "thermoelastic"))
sys.path.insert(0, str(HERE))

import catory  # noqa: E402
import oracles  # noqa: E402

LENGTH = 0.4
HEIGHT = 0.2
LAYER_HEIGHT = 0.1
THICKNESS = 0.01
T_BOTTOM = 100.0
T_TOP = 20.0
REFERENCE = 20.0
APPLIED_FLUX = 6000.0
LEVELS = (4, 8, 16, 32)

# Bottom layer then top layer, each (thickness_m, k_W_mK, E_Pa, nu, alpha_1_K).
LAYER_PROPERTIES = (
    (LAYER_HEIGHT, 10.0, 210e9, 0.30, 12e-6),
    (LAYER_HEIGHT, 30.0, 70e9, 0.33, 24e-6),
)

PLANE_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood", "plane/src/*.blood")
THERMAL_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood", "thermal/src/*.blood")
ALL_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood",
                       "plane/src/*.blood", "thermal/src/*.blood")

REL = 1e-7
BALANCE = 1e-8
ORDER_U = (1.65, 2.15)
ORDER_S = (0.80, 1.20)


def materials_from_properties(properties=LAYER_PROPERTIES):
    return tuple(catory.Material(conductivity=k, young=e, poisson=nu, alpha=alpha)
                 for _, k, e, nu, alpha in properties)


def layers_from_materials(materials, properties=LAYER_PROPERTIES):
    return tuple((thickness, material.conductivity, material.young,
                  material.poisson, material.alpha)
                 for (thickness, *_), material in zip(properties, materials))


def make_mesh(ny):
    if ny < 2 or ny % 2:
        raise ValueError("ny must be even and at least 2 so y = 0.1 m is a mesh line")
    return catory.rectangle(LENGTH, HEIGHT, 2 * ny, ny)


def layer_groups(mesh):
    """Reusable cell groups split at the horizontal interface y = 0.1 m."""
    lower, upper = [], []
    for cell, nodes in enumerate(mesh.cells):
        y = math.fsum(mesh.points[n][1] for n in nodes) / len(nodes)
        if abs(y - LAYER_HEIGHT) < 1e-12:
            raise ValueError("a cell centroid lies on the material interface")
        (lower if y < LAYER_HEIGHT else upper).append(cell)
    return mesh.cell_group(lower), mesh.cell_group(upper)


def node_at(mesh, x, y, tol=1e-12):
    matches = [n for n, (px, py) in enumerate(mesh.points)
               if abs(px - x) <= tol and abs(py - y) <= tol]
    if len(matches) != 1:
        raise RuntimeError(f"expected one node at {(x, y)}, found {matches}")
    return matches[0]


def reference_for(materials, properties=LAYER_PROPERTIES):
    return oracles.multilayer_plane_stress_reference(
        layers_from_materials(materials, properties),
        LENGTH, T_BOTTOM, T_TOP, REFERENCE)


def end_loads(mesh, reference):
    """Consistent nodal forces of the analytical end tractions, edge by edge.

    On x = L the outward normal is +x and the traction is (+sigma_xx, 0); on
    x = 0 it is (-sigma_xx, 0).  Each boundary edge is integrated with the two
    endpoint values l and h of its own layer, including the edge ending at the
    interface where the two layers have different limiting stresses.  No
    discontinuity is averaged.
    """
    height = reference["height_m"]
    tol = 1e-12 * max(1.0, height)
    forces = {}
    for side, sign in (("xmin", -1.0), ("xmax", 1.0)):
        for facet in mesh.group(side):
            a, b = sorted(facet, key=lambda node: mesh.points[node][1])
            ya, yb = mesh.points[a][1], mesh.points[b][1]
            if yb - ya <= tol:
                raise ValueError("an end edge must be vertical with positive length")
            mid = 0.5 * (ya + yb)
            layer = next((item for item in reference["layers"]
                          if item["y0_m"] - tol <= mid <= item["y1_m"] + tol), None)
            if layer is None:
                raise ValueError("end edge does not belong to one layer")
            if not (layer["y0_m"] - tol <= ya and yb <= layer["y1_m"] + tol):
                raise ValueError("end edge crosses a material interface")
            l = layer["sigma_xx_const_Pa"] + layer["sigma_xx_slope_Pa_per_m"] * ya
            h = layer["sigma_xx_const_Pa"] + layer["sigma_xx_slope_Pa_per_m"] * yb
            d = yb - ya
            fa = sign * THICKNESS * d * (2.0 * l + h) / 6.0
            fb = sign * THICKNESS * d * (l + 2.0 * h) / 6.0
            forces[(a, 0)] = forces.get((a, 0), 0.0) + fa
            forces[(b, 0)] = forces.get((b, 0), 0.0) + fb
    return forces


def fixed_dofs(mesh, reference):
    n0 = node_at(mesh, 0.0, 0.0)
    n_l = node_at(mesh, LENGTH, 0.0)
    _, uy_l = oracles.multilayer_displacement(reference, LENGTH, 0.0)
    return {(n0, 0): 0.0, (n0, 1): 0.0, (n_l, 1): uy_l}


def build_models(mesh, lower, upper, materials):
    """Thermal and plane models of the bilayer scenario for `materials`.

    Reusing the same mesh, groups and function with substituted materials does
    not change the scenario definition.
    """
    reference = reference_for(materials)
    thermal = catory.ThermalModel(
        mesh, materials[0].conductivity, thickness=THICKNESS,
        temperature_unit="degC")
    thermal.assign_material(lower, materials[0])
    thermal.assign_material(upper, materials[1])
    thermal.temperature("ymin", T_BOTTOM)
    thermal.temperature("ymax", T_TOP)
    thermal.flux("ymin", APPLIED_FLUX)

    plane = catory.PlaneModel(
        mesh, materials[0].young, materials[0].poisson, THICKNESS)
    plane.assign_material(lower, materials[0])
    plane.assign_material(upper, materials[1])
    fixed = fixed_dofs(mesh, reference)
    for (node, axis), value in fixed.items():
        plane.fix(node, **{"ux" if axis == 0 else "uy": value})
    applied = end_loads(mesh, reference)
    for (node, axis), value in applied.items():
        plane.force(node, **{"fx" if axis == 0 else "fy": value})
    return thermal, plane, reference, fixed, applied


def max_diff(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("incompatible field sizes")
    return max(abs(a - b) for a, b in zip(actual, expected))


def max_stress_diff(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("incompatible cell counts")
    if any(len(row) != 3 for field in (actual, expected) for row in field):
        raise ValueError("plane stress needs three components")
    return max(abs(a - b) for row_a, row_b in zip(actual, expected)
               for a, b in zip(row_a, row_b))


def flatten_vectors(rows):
    return [value for row in rows for value in row]


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def exact_stresses(reference, mesh):
    return [oracles.multilayer_stress(
        reference, math.fsum(mesh.points[n][1] for n in cell) / len(cell))
        for cell in mesh.cells]


def stress_l2_error(mesh, stresses, exact):
    terms = []
    for cell, (sxx, syy, sxy), (exx, eyy, exy) in zip(
            mesh.cells, stresses, exact):
        area, _ = oracles.element_geometry(mesh.points, cell)
        terms.append(area * ((sxx - exx) ** 2 + (syy - eyy) ** 2
                             + 2.0 * (sxy - exy) ** 2))
    return math.sqrt(math.fsum(terms))


def independent_stresses(mesh, displacement, temperatures, ref, lower, upper,
                         materials):
    """Element stresses rebuilt from nodal displacement and layer properties."""
    lower_cells = set(lower.cells)
    delta = [t - REFERENCE for t in temperatures]
    stresses = []
    for cell_index, cell in enumerate(mesh.cells):
        material = materials[0] if cell_index in lower_cells else materials[1]
        _, _, exx, eyy, gxy = oracles.element_strain(mesh, cell, displacement)
        thermal = material.alpha * math.fsum(delta[n] for n in cell) / 3.0
        matrix = oracles.plane_stress_matrix(material.young, material.poisson)
        elastic = (exx - thermal, eyy - thermal, gxy)
        stresses.append(tuple(
            math.fsum(matrix[row][col] * elastic[col] for col in range(3))
            for row in range(3)))
    return stresses


def scales(reference, mesh):
    exact_u = [oracles.multilayer_displacement(reference, x, y)
               for x, y in mesh.points]
    u_scale = max(abs(value) for pair in exact_u for value in pair)
    sigma_scale = max(
        abs(layer["sigma_xx_y0_Pa"]) for layer in reference["layers"])
    force_scale = sigma_scale * THICKNESS * HEIGHT
    moment_scale = force_scale * LENGTH
    return u_scale, sigma_scale, force_scale, moment_scale


def thermal_metrics(thermal, reference):
    expected_temperature = [oracles.multilayer_temperature(reference, y)
                            for _, y in thermal.mesh.points]
    temperature_error = max_diff(thermal.temperature, expected_temperature)
    qx_exact, qy_exact = reference["heat_flux_W_m2"]
    flux_error = max(max(abs(q[0] - qx_exact), abs(q[1] - qy_exact))
                     for q in thermal.flux)
    expected_flux_load = APPLIED_FLUX * LENGTH * THICKNESS
    energy = dict(thermal.energy)
    return {
        "method": thermal.method,
        "iterations": thermal.iterations,
        "residual": thermal.residual,
        "factor_bytes": thermal.factor_bytes,
        "temperature_error_degC": temperature_error,
        "flux_error_W_m2": flux_error,
        "flux_error_scaled": flux_error / abs(qy_exact),
        "boundary_flux_expected_W": expected_flux_load,
        "boundary_flux_error_W": abs(
            energy["boundary_flux_W"] - expected_flux_load),
        "reaction_error_W": abs(energy["reaction_W"] + expected_flux_load),
        "source_W": energy["source_W"],
        "boundary_flux_W": energy["boundary_flux_W"],
        "reaction_W": energy["reaction_W"],
        "imbalance_W": energy["imbalance_W"],
        "energy_imbalance_abs_W": abs(energy["imbalance_W"]),
    }


def mechanical_metrics(mesh, result, reference, fixed, applied,
                       temperatures, lower, upper, materials):
    u_scale, sigma_scale, force_scale, moment_scale = scales(reference, mesh)
    exact_u = lambda x, y: oracles.multilayer_displacement(reference, x, y)
    error_norm, exact_norm, relative = oracles.displacement_l2_error(
        mesh, result.displacement, exact_u)
    prescribed_error = max(
        abs(result.displacement[node][axis] - value)
        for (node, axis), value in fixed.items())
    exact = exact_stresses(reference, mesh)
    stress_error = stress_l2_error(mesh, result.stress, exact)
    stress_max_error = max_stress_diff(result.stress, exact)
    rebuilt = independent_stresses(
        mesh, result.displacement, temperatures, reference, lower, upper,
        materials)
    postprocess_gap = max_stress_diff(result.stress, rebuilt)

    reaction_totals = oracles.force_moment_totals(mesh, result.reaction)
    zero_reaction = [(0.0, 0.0)] * len(mesh.points)
    applied_totals = oracles.force_moment_totals(
        mesh, zero_reaction, extra_forces=applied)
    equilibrium = result.equilibrium
    support_reaction = max(
        abs(result.reaction[node][axis])
        for (node, axis) in fixed)

    # Two-sided interface information: nearest element rows below and above.
    dy = HEIGHT / len(mesh.group("xmin"))
    near_lower = [stress[0] for cell, stress in zip(mesh.cells, result.stress)
                  if min(mesh.points[n][1] for n in cell) >= LAYER_HEIGHT - dy - 1e-12
                  and max(mesh.points[n][1] for n in cell) <= LAYER_HEIGHT + 1e-12]
    near_upper = [stress[0] for cell, stress in zip(mesh.cells, result.stress)
                  if min(mesh.points[n][1] for n in cell) >= LAYER_HEIGHT - 1e-12
                  and max(mesh.points[n][1] for n in cell) <= LAYER_HEIGHT + dy + 1e-12]
    interface_lower = math.fsum(near_lower) / len(near_lower)
    interface_upper = math.fsum(near_upper) / len(near_upper)
    expected_jump = (reference["layers"][0]["sigma_xx_y1_Pa"]
                     - reference["layers"][1]["sigma_xx_y0_Pa"])
    return {
        "method": result.method,
        "iterations": result.iterations,
        "residual": result.residual,
        "factor_bytes": result.factor_bytes,
        "prescribed_error_m": prescribed_error,
        "prescribed_error_scaled": prescribed_error / u_scale,
        "displacement_l2_error_norm": error_norm,
        "displacement_l2_exact_norm": exact_norm,
        "displacement_l2_relative": relative,
        "stress_l2_error_Pa_m": stress_error,
        "stress_l2_error_scaled": stress_error / (sigma_scale * math.sqrt(LENGTH * HEIGHT)),
        "stress_max_error_Pa": stress_max_error,
        "stress_max_error_scaled": stress_max_error / sigma_scale,
        "stress_postprocess_gap_Pa": postprocess_gap,
        "stress_postprocess_gap_scaled": postprocess_gap / sigma_scale,
        "support_reaction_max_N": support_reaction,
        "support_reaction_scaled": support_reaction / force_scale,
        "reaction_force_balance_N": max(
            abs(reaction_totals["sum_fx_N"]), abs(reaction_totals["sum_fy_N"])),
        "reaction_force_balance_scaled": max(
            abs(reaction_totals["sum_fx_N"]),
            abs(reaction_totals["sum_fy_N"])) / force_scale,
        "reaction_moment_balance_Nm": abs(reaction_totals["sum_mz_Nm"]),
        "reaction_moment_balance_scaled": abs(
            reaction_totals["sum_mz_Nm"]) / moment_scale,
        "applied_load_force_balance_N": max(
            abs(applied_totals["sum_fx_N"]), abs(applied_totals["sum_fy_N"])),
        "applied_load_force_balance_scaled": max(
            abs(applied_totals["sum_fx_N"]),
            abs(applied_totals["sum_fy_N"])) / force_scale,
        "applied_load_moment_balance_Nm": abs(applied_totals["sum_mz_Nm"]),
        "applied_load_moment_balance_scaled": abs(
            applied_totals["sum_mz_Nm"]) / moment_scale,
        "reported_equilibrium_force_N": max(
            abs(equilibrium["sum_fx_N"]), abs(equilibrium["sum_fy_N"])),
        "reported_equilibrium_force_scaled": max(
            abs(equilibrium["sum_fx_N"]),
            abs(equilibrium["sum_fy_N"])) / force_scale,
        "reported_equilibrium_moment_Nm": abs(equilibrium["sum_mz_Nm"]),
        "reported_equilibrium_moment_scaled": abs(
            equilibrium["sum_mz_Nm"]) / moment_scale,
        "interface_stress_lower_Pa": interface_lower,
        "interface_stress_upper_Pa": interface_upper,
        "interface_jump_Pa": interface_lower - interface_upper,
        "interface_jump_expected_Pa": expected_jump,
        "interface_jump_error_Pa": abs(interface_lower - interface_upper
                                       - expected_jump),
        "interface_jump_error_scaled": abs(
            interface_lower - interface_upper - expected_jump) / abs(expected_jump),
    }


def measure_level(ny, plane_binary, thermal_binary, materials=None):
    mesh = make_mesh(ny)
    lower, upper = layer_groups(mesh)
    materials = materials_from_properties() if materials is None else materials
    reference = reference_for(materials)
    u_scale, sigma_scale, force_scale, moment_scale = scales(reference, mesh)

    thermal_results = {}
    thermal_records = {}
    for method, direct in (("cg", False), ("ldlt", True)):
        thermal_model, plane_model, reference, fixed, applied = build_models(
            mesh, lower, upper, materials)
        field = thermal_model.solve(binary=thermal_binary, direct=direct)
        thermal_results[method] = field
        thermal_records[method] = thermal_metrics(field, reference)

    # Both thermal fields are identical to solver tolerance; use the CG field
    # for the mechanical solve, as in a normal coupled workflow.
    field = thermal_results["cg"]
    temperatures = field.temperature
    plane_records = {}
    plane_results = {}
    for method, direct in (("cg", False), ("ldlt", True)):
        thermal_model, plane_model, reference, fixed, applied = build_models(
            mesh, lower, upper, materials)
        plane_model.thermal_expansion(field, reference=REFERENCE, unit="degC")
        result = plane_model.solve(binary=plane_binary, direct=direct)
        plane_results[method] = result
        plane_records[method] = mechanical_metrics(
            mesh, result, reference, fixed, applied, temperatures,
            lower, upper, materials)

    thermal_gap = {
        "temperature_gap_degC": max_diff(
            thermal_results["cg"].temperature,
            thermal_results["ldlt"].temperature),
        "flux_gap_scaled": max(
            max(abs(a - b) for a, b in zip(qc, qd))
            for qc, qd in zip(thermal_results["cg"].flux,
                              thermal_results["ldlt"].flux)) / APPLIED_FLUX,
        "energy_gap_W": max(
            abs(thermal_results["cg"].energy[key]
                - thermal_results["ldlt"].energy[key])
            for key in ("source_W", "boundary_flux_W", "reaction_W", "imbalance_W")),
    }
    plane_gap = {
        "displacement_gap_scaled": max_diff(
            flatten_vectors(plane_results["cg"].displacement),
            flatten_vectors(plane_results["ldlt"].displacement)) / u_scale,
        "stress_gap_scaled": max_stress_diff(
            plane_results["cg"].stress,
            plane_results["ldlt"].stress) / sigma_scale,
        "reaction_gap_scaled": max_diff(
            flatten_vectors(plane_results["cg"].reaction),
            flatten_vectors(plane_results["ldlt"].reaction)) / force_scale,
    }
    fixed = fixed_dofs(mesh, reference)
    nodes = len(mesh.points)
    return {
        "ny": ny,
        "nx": 2 * ny,
        "h_m": LENGTH / (2 * ny),
        "nodes": nodes,
        "elements": len(mesh.cells),
        "dofs": 2 * nodes,
        "fixed_dofs": len(fixed),
        "free_dofs": 2 * nodes - len(fixed),
        "thermal": thermal_records,
        "thermal_cg_ldlt": thermal_gap,
        "cg": plane_records["cg"],
        "ldlt": plane_records["ldlt"],
        "cg_ldlt": plane_gap,
    }


def add_orders(levels):
    for coarse, fine in zip(levels, levels[1:]):
        fine["order_u"] = math.log2(
            coarse["cg"]["displacement_l2_relative"]
            / fine["cg"]["displacement_l2_relative"])
        fine["order_s"] = math.log2(
            coarse["cg"]["stress_l2_error_Pa_m"]
            / fine["cg"]["stress_l2_error_Pa_m"])


def thresholds():
    thermal = {
        "solver_residual": 1e-8,
        "temperature_error_degC": 1e-6,
        "flux_error_scaled": 1e-6,
        "energy_imbalance_W": 1e-9,
        "boundary_flux_error_W": 1e-9,
        "reaction_error_W": 1e-9,
        "cg_ldlt_temperature_gap_degC": REL,
        "cg_ldlt_flux_gap_scaled": 1e-6,
        "cg_ldlt_energy_gap_W": 1e-9,
    }
    mechanics = {
        "solver_residual": 1e-8,
        "prescribed_error_scaled": 1e-11,
        "support_reaction_scaled": 1e-8,
        "stress_postprocess_gap_scaled": 1e-7,
        "reaction_force_balance_scaled": BALANCE,
        "reaction_moment_balance_scaled": BALANCE,
        "applied_load_force_balance_scaled": BALANCE,
        "applied_load_moment_balance_scaled": BALANCE,
        "reported_equilibrium_force_scaled": BALANCE,
        "reported_equilibrium_moment_scaled": BALANCE,
        "cg_ldlt_displacement_gap_scaled": REL,
        "cg_ldlt_stress_gap_scaled": REL,
        "cg_ldlt_reaction_gap_scaled": REL,
    }
    convergence = {
        "order_u_finest_min": ORDER_U[0],
        "order_u_finest_max": ORDER_U[1],
        "order_s_finest_min": ORDER_S[0],
        "order_s_finest_max": ORDER_S[1],
        "finest_displacement_l2_relative_max": 1e-2,
        "finest_stress_l2_error_scaled_max": 0.1,
        "finest_interface_jump_error_scaled_max": 0.05,
    }
    return {"thermal": thermal, "mechanics": mechanics,
            "convergence": convergence}


def check_thermal(levels, limits, failures):
    for level in levels:
        prefix = f"thermal/ny={level['ny']}"
        for method in ("cg", "ldlt"):
            metrics = level["thermal"][method]
            if metrics["residual"] > limits["solver_residual"]:
                failures.append(f"{prefix}/{method}: solver residual")
            for key, source in (
                    ("temperature_error_degC", "temperature_error_degC"),
                    ("flux_error_scaled", "flux_error_scaled"),
                    ("boundary_flux_error_W", "boundary_flux_error_W"),
                    ("reaction_error_W", "reaction_error_W")):
                value = metrics[source]
                if value > limits[key]:
                    failures.append(
                        f"{prefix}/{method}: {source} = {value:.3e} > {limits[key]:.3e}")
            value = abs(metrics["imbalance_W"])
            if value > limits["energy_imbalance_W"]:
                failures.append(
                    f"{prefix}/{method}: energy_imbalance_W = {value:.3e} > "
                    f"{limits['energy_imbalance_W']:.3e}")
        gaps = level["thermal_cg_ldlt"]
        for key, source in (
                ("cg_ldlt_temperature_gap_degC", "temperature_gap_degC"),
                ("cg_ldlt_flux_gap_scaled", "flux_gap_scaled"),
                ("cg_ldlt_energy_gap_W", "energy_gap_W")):
            value = gaps[source]
            if value > limits[key]:
                failures.append(
                    f"{prefix}: {key} = {value:.3e} > {limits[key]:.3e}")


def check_mechanics(levels, limits, failures):
    for level in levels:
        prefix = f"bilayer/ny={level['ny']}"
        for method in ("cg", "ldlt"):
            metrics = level[method]
            if metrics["residual"] > limits["solver_residual"]:
                failures.append(f"{prefix}/{method}: solver residual")
            for key in ("prescribed_error_scaled", "support_reaction_scaled",
                        "stress_postprocess_gap_scaled",
                        "reaction_force_balance_scaled",
                        "reaction_moment_balance_scaled",
                        "applied_load_force_balance_scaled",
                        "applied_load_moment_balance_scaled",
                        "reported_equilibrium_force_scaled",
                        "reported_equilibrium_moment_scaled"):
                if metrics[key] > limits[key]:
                    failures.append(
                        f"{prefix}/{method}: {key} = {metrics[key]:.3e} > "
                        f"{limits[key]:.3e}")
        gaps = level["cg_ldlt"]
        for key, source in (
                ("cg_ldlt_displacement_gap_scaled", "displacement_gap_scaled"),
                ("cg_ldlt_stress_gap_scaled", "stress_gap_scaled"),
                ("cg_ldlt_reaction_gap_scaled", "reaction_gap_scaled")):
            value = gaps[source]
            if value > limits[key]:
                failures.append(
                    f"{prefix}: {key} = {value:.3e} > {limits[key]:.3e}")


def check_convergence(levels, limits, failures):
    if len(levels) < 2:
        failures.append("convergence: at least two mesh levels are required")
        return
    for coarse, fine in zip(levels, levels[1:]):
        prefix = f"convergence/ny={fine['ny']}"
        for method in ("cg", "ldlt"):
            if (fine[method]["displacement_l2_relative"]
                    >= coarse[method]["displacement_l2_relative"]):
                failures.append(
                    f"{prefix}/{method}: displacement error did not decrease")
            if (fine[method]["stress_l2_error_Pa_m"]
                    >= coarse[method]["stress_l2_error_Pa_m"]):
                failures.append(
                    f"{prefix}/{method}: stress error did not decrease")
        if fine["order_u"] <= 0:
            failures.append(f"{prefix}: non-positive displacement order")
        if fine["order_s"] <= 0:
            failures.append(f"{prefix}: non-positive stress order")
    finest = levels[-1]
    for method in ("cg", "ldlt"):
        metrics = finest[method]
        expected = metrics["interface_jump_expected_Pa"]
        error = abs(metrics["interface_jump_Pa"] - expected) / abs(expected)
        if not (error <= limits["finest_interface_jump_error_scaled_max"]
                and math.isclose(error, metrics["interface_jump_error_scaled"])):
            failures.append(f"convergence/{method}: interface jump error {error:.6g} "
                            "above limit or inconsistent")
    if not (limits["order_u_finest_min"] <= finest["order_u"]
            <= limits["order_u_finest_max"]):
        failures.append(
            f"convergence: finest displacement order {finest['order_u']:.6f} "
            "outside bounds")
    if not (limits["order_s_finest_min"] <= finest["order_s"]
            <= limits["order_s_finest_max"]):
        failures.append(
            f"convergence: finest stress order {finest['order_s']:.6f} "
            "outside bounds")
    if (finest["cg"]["displacement_l2_relative"]
            > limits["finest_displacement_l2_relative_max"]):
        failures.append(
            "convergence: finest displacement L2 relative error above limit")
    if (finest["cg"]["stress_l2_error_scaled"]
            > limits["finest_stress_l2_error_scaled_max"]):
        failures.append(
            "convergence: finest stress L2 error above limit")


def check_report(report, limits, failures):
    check_thermal(report["levels"], limits["thermal"], failures)
    check_mechanics(report["levels"], limits["mechanics"], failures)
    check_convergence(report["levels"], limits["convergence"], failures)


def source_files(patterns):
    files = []
    for pattern in patterns:
        found = sorted(p.relative_to(REPOSITORY).as_posix()
                       for p in REPOSITORY.glob(pattern) if p.is_file())
        if not found:
            raise RuntimeError(f"no solver source matches {pattern}")
        for name in found:
            if name not in files:
                files.append(name)
    return files


def sources_sha256(patterns):
    digest = hashlib.sha256()
    for name in source_files(patterns):
        content = (REPOSITORY / name).read_bytes()
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


def first_line(command):
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout.splitlines()[0]
    except (OSError, IndexError):
        return "unknown"


def proc_field(path, name):
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(name):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def environment(plane_binary, thermal_binary):
    cores = set()
    try:
        package = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "physical id":
                package = value.strip()
            elif key.strip() == "core id":
                cores.add((package, value.strip()))
    except OSError:
        pass
    blood = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
    return {
        "cpu": proc_field("/proc/cpuinfo", "model name"),
        "physical_cores": len(cores) or None,
        "logical_cpus": os.cpu_count(),
        "memory_total": proc_field("/proc/meminfo", "MemTotal"),
        "kernel": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "blood": first_line([blood, "--version"]),
        "clang": first_line(["clang", "--version"]),
        "solver_sources": source_files(ALL_SOURCE_PATTERNS),
        "solver_sources_sha256": sources_sha256(ALL_SOURCE_PATTERNS),
        "plane_sources_sha256": sources_sha256(PLANE_SOURCE_PATTERNS),
        "thermal_sources_sha256": sources_sha256(THERMAL_SOURCE_PATTERNS),
        "plane_binary_sha256": hashlib.sha256(plane_binary.read_bytes()).hexdigest(),
        "thermal_binary_sha256": hashlib.sha256(
            thermal_binary.read_bytes()).hexdigest(),
    }


def reference_record(reference, materials):
    layers = []
    for layer in reference["layers"]:
        layers.append({
            "index": layer["index"],
            "y0_m": layer["y0_m"], "y1_m": layer["y1_m"],
            "T0_degC": layer["T0"], "T1_degC": layer["T1"],
            "temperature_slope_degC_per_m": layer["temperature_slope_per_m"],
            "conductivity_W_mK": layer["conductivity_W_mK"],
            "young_Pa": layer["young_Pa"], "poisson": layer["poisson"],
            "alpha_per_K": layer["alpha_per_K"],
            "sigma_xx_y0_Pa": layer["sigma_xx_y0_Pa"],
            "sigma_xx_y1_Pa": layer["sigma_xx_y1_Pa"],
            "sigma_xx_slope_Pa_per_m": layer["sigma_xx_slope_Pa_per_m"],
        })
    l0 = reference["layers"][0]
    l1 = reference["layers"][1]
    sum_lh = (l0["sigma_xx_y0_Pa"] + l0["sigma_xx_y1_Pa"]
              + l1["sigma_xx_y0_Pa"] + l1["sigma_xx_y1_Pa"])
    weighted = ((l0["sigma_xx_y0_Pa"] + 2.0 * l0["sigma_xx_y1_Pa"])
                + (4.0 * l1["sigma_xx_y0_Pa"] + 5.0 * l1["sigma_xx_y1_Pa"]))
    uy_l = oracles.multilayer_displacement(reference, LENGTH, 0.0)[1]
    A = reference["strain_axial_at_y0"]
    B = reference["strain_gradient_per_m"]
    return {
        "y_interfaces_m": reference["y_interfaces_m"],
        "T_interfaces_degC": reference["T_interfaces"],
        "heat_flux_W_m2": list(reference["heat_flux_W_m2"]),
        "strain_axial_at_y0": A,
        "strain_gradient_per_m": B,
        "free_strain_micro_at_y0": A * 1e6,
        "free_strain_micro_at_interface": (A + B * LAYER_HEIGHT) * 1e6,
        "go_strain_formula_check": {
            "z0": (11040.0 - 5880.0 * 0.0) / 13.0,
            "z1": (11040.0 - 5880.0 * 1.0) / 13.0,
        },
        "interface_sigma_xx_Pa": [l0["sigma_xx_y1_Pa"], l1["sigma_xx_y0_Pa"]],
        "interface_jump_Pa": l0["sigma_xx_y1_Pa"] - l1["sigma_xx_y0_Pa"],
        "support_uy_at_L0_m": uy_l,
        "support_uy_curvature_formula_m": -0.5 * B * LENGTH * LENGTH,
        "layer_identities_Pa": {
            "sum_l_plus_h": sum_lh,
            "sum_weighted_3i1_l_3i2_h": weighted,
        },
        "layers": layers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plane-binary", type=Path,
                        default=REPOSITORY / "plane" / "build" / "plane")
    parser.add_argument("--thermal-binary", type=Path,
                        default=REPOSITORY / "thermal" / "build" / "thermal")
    parser.add_argument("--json", type=Path, help="write the report to this file")
    args = parser.parse_args()
    plane_binary = args.plane_binary.resolve()
    thermal_binary = args.thermal_binary.resolve()
    for name, binary in (("plane", plane_binary), ("thermal", thermal_binary)):
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            print(f"{name} solver not found or not executable at {binary}; "
                  f"build with make -C {name} {name}", file=sys.stderr)
            return 2

    materials = materials_from_properties()
    reference = reference_for(materials)
    levels = []
    for ny in LEVELS:
        level = measure_level(ny, plane_binary, thermal_binary, materials)
        levels.append(level)
        print(f"bilayer ny={ny} free={level['free_dofs']} "
              f"u={level['cg']['displacement_l2_relative']:.3e} "
              f"s={level['cg']['stress_l2_error_Pa_m']:.3e}", file=sys.stderr)
    add_orders(levels)
    limits = thresholds()
    failures = []
    report = {
        "case": "bicouche_plan_stress_t3",
        "parameters": {
            "length_m": LENGTH, "height_m": HEIGHT,
            "layer_height_m": LAYER_HEIGHT, "thickness_m": THICKNESS,
            "T_bottom_degC": T_BOTTOM, "T_top_degC": T_TOP,
            "reference_degC": REFERENCE,
            "applied_flux_W_m2": APPLIED_FLUX,
            "levels_ny": list(LEVELS),
        },
        "materials": {
            "lower": {"conductivity": materials[0].conductivity,
                      "young": materials[0].young,
                      "poisson": materials[0].poisson,
                      "alpha": materials[0].alpha},
            "upper": {"conductivity": materials[1].conductivity,
                      "young": materials[1].young,
                      "poisson": materials[1].poisson,
                      "alpha": materials[1].alpha},
        },
        "reference": reference_record(reference, materials),
        "levels": levels,
        "thresholds": limits,
    }
    check_report(report, limits, failures)
    report["failures"] = failures
    report["passed"] = not failures
    report["summary"] = {
        "max_thermal_temperature_error_degC": max(
            level["thermal"][m]["temperature_error_degC"]
            for level in levels for m in ("cg", "ldlt")),
        "max_thermal_flux_error_scaled": max(
            level["thermal"][m]["flux_error_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_thermal_energy_imbalance_W": max(
            level["thermal"][m]["energy_imbalance_abs_W"]
            for level in levels for m in ("cg", "ldlt")),
        "max_thermal_cg_ldlt_temperature_gap_degC": max(
            level["thermal_cg_ldlt"]["temperature_gap_degC"] for level in levels),
        "max_displacement_l2_relative_finest":
            levels[-1]["cg"]["displacement_l2_relative"],
        "finest_displacement_order": levels[-1]["order_u"],
        "finest_stress_order": levels[-1]["order_s"],
        "max_prescribed_error_scaled": max(
            level[m]["prescribed_error_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_support_reaction_scaled": max(
            level[m]["support_reaction_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_stress_postprocess_gap_scaled": max(
            level[m]["stress_postprocess_gap_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_reaction_force_balance_scaled": max(
            level[m]["reaction_force_balance_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_reaction_moment_balance_scaled": max(
            level[m]["reaction_moment_balance_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_applied_load_force_balance_scaled": max(
            level[m]["applied_load_force_balance_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_applied_load_moment_balance_scaled": max(
            level[m]["applied_load_moment_balance_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_reported_equilibrium_force_scaled": max(
            level[m]["reported_equilibrium_force_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_reported_equilibrium_moment_scaled": max(
            level[m]["reported_equilibrium_moment_scaled"]
            for level in levels for m in ("cg", "ldlt")),
        "max_cg_ldlt_displacement_gap_scaled": max(
            level["cg_ldlt"]["displacement_gap_scaled"] for level in levels),
        "max_cg_ldlt_stress_gap_scaled": max(
            level["cg_ldlt"]["stress_gap_scaled"] for level in levels),
        "max_cg_ldlt_reaction_gap_scaled": max(
            level["cg_ldlt"]["reaction_gap_scaled"] for level in levels),
    }
    report["environment"] = environment(plane_binary, thermal_binary)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            report, indent=2, allow_nan=False, sort_keys=True) + "\n",
            encoding="utf-8")
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("bilayer validation PASS", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
