#!/usr/bin/env python3
"""Coupled steady-conduction -> plane-stress T3 thermoelasticity measurement.

Runs the real ``thermal`` and ``plane`` Blood binaries through
``ThermalModel.solve()`` and ``PlaneModel.thermal_expansion(result, ...)`` on
the same mesh. Standard library only; SI units unless a field name says
otherwise. The analytical oracles live in ``oracles.py`` and are independent
of the finite-element assembly.

    make -C plane plane && make -C thermal thermal
    python3 -I plane/validation/thermoelastic/measure.py \
        --json plane/validation/thermoelastic/results.new.json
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
sys.path.insert(0, str(HERE))

import catory  # noqa: E402
import oracles  # noqa: E402

LENGTH = 0.4
HEIGHT = 0.2
THICKNESS = 0.01
YOUNG = 210e9
POISSON = 0.3
ALPHA = 12e-6
CONDUCTIVITY = 50.0
REFERENCE_K = 300.0
HOT_K = 350.0
REFERENCE_C = 26.85
HOT_C = 76.85
DELTA = 50.0
GX = 20.0
GY = 30.0
LEVELS = (4, 8, 16, 32)

# Tolerances used by the existing acceptance tests and verdict.
REL = 1e-7
BALANCE = 1e-8
GRADIENT_ORDER_U = (1.65, 2.15)
GRADIENT_ORDER_S = (0.80, 1.20)

PLANE_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood", "plane/src/*.blood")
THERMAL_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood", "thermal/src/*.blood")
ALL_SOURCE_PATTERNS = ("workspace.blood", "fem/*.blood",
                       "plane/src/*.blood", "thermal/src/*.blood")


def make_mesh(ny):
    return catory.rectangle(LENGTH, HEIGHT, 2 * ny, ny)


def node_at(mesh, x, y, tol=1e-12):
    matches = [n for n, (px, py) in enumerate(mesh.points)
               if abs(px - x) <= tol and abs(py - y) <= tol]
    if len(matches) != 1:
        raise RuntimeError(f"expected one node at {(x, y)}, found {matches}")
    return matches[0]


def supports_uniform(mesh, kind):
    """Explicit supports; only the listed degrees of freedom are prescribed."""
    n0 = node_at(mesh, 0.0, 0.0)
    n_l = node_at(mesh, LENGTH, 0.0)
    if kind == "free":
        return {(n0, 0): 0.0, (n0, 1): 0.0, (n_l, 1): 0.0}
    if kind == "uniaxial":
        fixed = {}
        for node in mesh.nodes("xmin") + mesh.nodes("xmax"):
            fixed[node, 0] = 0.0
        fixed[n0, 1] = 0.0
        return fixed
    if kind == "biaxial":
        fixed = {}
        for side in ("xmin", "xmax", "ymin", "ymax"):
            for node in mesh.nodes(side):
                fixed[node, 0] = 0.0
                fixed[node, 1] = 0.0
        return fixed
    raise ValueError(kind)


def supports_gradient(mesh):
    n0 = node_at(mesh, 0.0, 0.0)
    n_l = node_at(mesh, LENGTH, 0.0)
    _, uy_l = oracles.linear_gradient_displacement(LENGTH, 0.0, ALPHA, GX, GY)
    return {(n0, 0): 0.0, (n0, 1): 0.0, (n_l, 1): uy_l}


def fix_all(model, fixed):
    for (node, axis), value in fixed.items():
        model.fix(node, **{"ux" if axis == 0 else "uy": value})


def uniform_thermal(mesh, temperature, unit, thermal_binary, direct=False):
    model = catory.ThermalModel(mesh, CONDUCTIVITY, thickness=THICKNESS,
                                temperature_unit=unit)
    model.temperature("xmin", temperature)
    return model.solve(binary=thermal_binary, direct=direct)


def gradient_thermal(mesh, thermal_binary, direct=False):
    model = catory.ThermalModel(mesh, CONDUCTIVITY, thickness=THICKNESS,
                                temperature_unit="K")
    boundary = set()
    for side in ("xmin", "xmax", "ymin", "ymax"):
        boundary.update(mesh.nodes(side))
    for node in sorted(boundary):
        x, y = mesh.points[node]
        model.temperature(node, oracles.linear_temperature(
            x, y, REFERENCE_K, GX, GY))
    return model.solve(binary=thermal_binary, direct=direct)


def plane_model(mesh, kind, fixed):
    model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
    fix_all(model, fixed)
    return model


def max_diff(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("incompatible field sizes")
    return max(abs(a - b) for a, b in zip(actual, expected))


def max_stress_diff(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("incompatible cell counts")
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


def counts(mesh, fixed):
    nodes = len(mesh.points)
    dofs = 2 * nodes
    return {
        "ny": None,  # filled by the caller
        "nodes": nodes,
        "elements": len(mesh.cells),
        "dofs": dofs,
        "fixed_dofs": len(fixed),
        "free_dofs": dofs - len(fixed),
    }


def uniform_exact(mesh, kind, delta):
    if kind == "free":
        exact_u = [oracles.uniform_free_displacement(x, y, ALPHA, delta)
                   for x, y in mesh.points]
        exact_stress = (0.0, 0.0, 0.0)
        exact_vm = 0.0
    elif kind == "uniaxial":
        exact_u = [oracles.uniaxial_prevented_displacement(
            x, y, POISSON, ALPHA, delta) for x, y in mesh.points]
        exact_stress = oracles.uniaxial_prevented_stress(YOUNG, ALPHA, delta)
        exact_vm = abs(exact_stress[0])
    elif kind == "biaxial":
        exact_u = [(0.0, 0.0)] * len(mesh.points)
        exact_stress = oracles.biaxial_prevented_stress(
            YOUNG, POISSON, ALPHA, delta)
        exact_vm = abs(exact_stress[0])
    else:
        raise ValueError(kind)
    return exact_u, exact_stress, exact_vm


def uniform_metrics(mesh, kind, delta, result, fixed):
    u_scale = max(ALPHA * abs(delta) * max(LENGTH, HEIGHT), 1e-300)
    sigma_scale = max(YOUNG * ALPHA * abs(delta) / (1.0 - POISSON), 1e-300)
    force_scale = max(sigma_scale * THICKNESS * max(LENGTH, HEIGHT), 1e-300)
    moment_scale = force_scale * max(LENGTH, HEIGHT)
    exact_u, exact_stress, exact_vm = uniform_exact(mesh, kind, delta)

    prescribed_error = max(
        abs(result.displacement[node][axis] - value)
        for (node, axis), value in fixed.items())
    displacement_error = max_diff(
        flatten_vectors(result.displacement),
        flatten_vectors(exact_u))
    stress_error = max_stress_diff(
        result.stress, [exact_stress] * len(mesh.cells))
    vm_error = max(abs(got - exact_vm) for got in result.von_mises)
    expected_reaction = oracles.expected_boundary_nodal_reactions(
        mesh, exact_stress, THICKNESS)
    reaction_error = max_diff(
        flatten_vectors(result.reaction), flatten_vectors(expected_reaction))
    delta_field = [delta] * len(mesh.points)
    recomputed = oracles.postprocess_thermal_stress(
        mesh, result.displacement, delta_field, YOUNG, POISSON, ALPHA)
    stress_postprocess_gap = max_stress_diff(result.stress, recomputed)

    face_error = 0.0
    max_face_reaction = 0.0
    for side in ("xmin", "xmax", "ymin", "ymax"):
        nx, ny = oracles.side_normal(side)
        sxx, syy, sxy = exact_stress
        normal_stress = sxx * nx * nx + syy * ny * ny + 2.0 * sxy * nx * ny
        length = math.fsum(mesh.measure(facet) for facet in mesh.group(side))
        expected_face = normal_stress * THICKNESS * length
        got_face = oracles.face_normal_resultant(mesh, result.reaction, side)
        face_error = max(face_error, abs(got_face - expected_face))
        max_face_reaction = max(max_face_reaction, abs(got_face))

    totals = oracles.force_moment_totals(mesh, result.reaction)
    force_balance = max(abs(totals["sum_fx_N"]), abs(totals["sum_fy_N"]))
    moment_balance = abs(totals["sum_mz_Nm"])
    eq = result.equilibrium
    reported_force = max(abs(eq["sum_fx_N"]), abs(eq["sum_fy_N"]))
    reported_moment = abs(eq["sum_mz_Nm"])
    return {
        "method": result.method,
        "iterations": result.iterations,
        "residual": result.residual,
        "factor_bytes": result.factor_bytes,
        "prescribed_error_m": prescribed_error,
        "prescribed_error_scaled": prescribed_error / u_scale,
        "displacement_error_m": displacement_error,
        "displacement_error_scaled": displacement_error / u_scale,
        "stress_error_Pa": stress_error,
        "stress_error_scaled": stress_error / sigma_scale,
        "von_mises_error_Pa": vm_error,
        "von_mises_error_scaled": vm_error / sigma_scale,
        "reaction_error_N": reaction_error,
        "reaction_error_scaled": reaction_error / force_scale,
        "max_face_reaction_N": max_face_reaction,
        "face_reaction_error_N": face_error,
        "face_reaction_error_scaled": face_error / force_scale,
        "stress_postprocess_gap_Pa": stress_postprocess_gap,
        "stress_postprocess_gap_scaled": stress_postprocess_gap / sigma_scale,
        "reaction_force_balance_N": force_balance,
        "reaction_force_balance_scaled": force_balance / force_scale,
        "reaction_moment_balance_Nm": moment_balance,
        "reaction_moment_balance_scaled": moment_balance / moment_scale,
        "reported_equilibrium_force_N": reported_force,
        "reported_equilibrium_force_scaled": reported_force / force_scale,
        "reported_equilibrium_moment_Nm": reported_moment,
        "reported_equilibrium_moment_scaled": reported_moment / moment_scale,
    }


def thermal_uniform_metrics(thermal, expected_k):
    error = max(abs((oracles.to_kelvin(t, thermal.temperature_unit))
                    - expected_k) for t in thermal.temperature)
    return {
        "iterations": thermal.iterations,
        "residual": thermal.residual,
        "method": thermal.method,
        "factor_bytes": thermal.factor_bytes,
        "temperature_error_K": error,
        "energy_imbalance_W": thermal.energy["imbalance_W"],
    }


def measure_uniform(kind, ny, thermal_binary, plane_binary):
    mesh = make_mesh(ny)
    fixed = supports_uniform(mesh, kind)
    thermal = uniform_thermal(mesh, HOT_K, "K", thermal_binary)
    thermal_info = thermal_uniform_metrics(thermal, HOT_K)
    level = counts(mesh, fixed)
    level["ny"] = ny
    level["nx"] = 2 * ny
    level["h_m"] = LENGTH / (2 * ny)
    level["thermal"] = thermal_info
    results = {}
    for method, direct in (("cg", False), ("ldlt", True)):
        model = plane_model(mesh, kind, fixed)
        model.thermal_expansion(thermal, alpha=ALPHA, reference=REFERENCE_K,
                                unit="K")
        result = model.solve(binary=plane_binary, direct=direct)
        results[method] = result
        level[method] = uniform_metrics(mesh, kind, DELTA, result, fixed)
    u_scale = ALPHA * abs(DELTA) * max(LENGTH, HEIGHT)
    sigma_scale = YOUNG * ALPHA * abs(DELTA) / (1.0 - POISSON)
    force_scale = sigma_scale * THICKNESS * max(LENGTH, HEIGHT)
    level["cg_ldlt"] = {
        "displacement_gap_scaled": max_diff(
            flatten_vectors(results["cg"].displacement),
            flatten_vectors(results["ldlt"].displacement)) / u_scale,
        "stress_gap_scaled": max_stress_diff(
            results["cg"].stress, results["ldlt"].stress) / sigma_scale,
        "reaction_gap_scaled": max_diff(
            flatten_vectors(results["cg"].reaction),
            flatten_vectors(results["ldlt"].reaction)) / force_scale,
    }
    return level


def gradient_metrics(mesh, result, fixed):
    u_scale = ALPHA * math.hypot(GX, GY) * LENGTH ** 2
    stress_scale = YOUNG * ALPHA * math.hypot(GX, GY) * HEIGHT
    force_scale = YOUNG * ALPHA * math.hypot(GX, GY) * THICKNESS * LENGTH * HEIGHT
    moment_scale = force_scale * LENGTH
    exact = lambda x, y: oracles.linear_gradient_displacement(
        x, y, ALPHA, GX, GY)
    error_norm, exact_norm, relative = oracles.displacement_l2_error(
        mesh, result.displacement, exact)
    delta = [oracles.linear_temperature(x, y, REFERENCE_K, GX, GY) - REFERENCE_K
             for x, y in mesh.points]
    expected_stress = oracles.postprocess_thermal_stress(
        mesh, result.displacement, delta, YOUNG, POISSON, ALPHA)
    postprocess_gap = max_stress_diff(result.stress, expected_stress)
    prescribed_error = max(
        abs(result.displacement[node][axis] - value)
        for (node, axis), value in fixed.items())
    totals = oracles.force_moment_totals(mesh, result.reaction)
    force_balance = max(abs(totals["sum_fx_N"]), abs(totals["sum_fy_N"]))
    moment_balance = abs(totals["sum_mz_Nm"])
    eq = result.equilibrium
    reported_force = max(abs(eq["sum_fx_N"]), abs(eq["sum_fy_N"]))
    reported_moment = abs(eq["sum_mz_Nm"])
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
        "stress_l2_norm_Pa_m": oracles.stress_l2_norm(mesh, result.stress),
        "stress_postprocess_gap_Pa": postprocess_gap,
        "stress_postprocess_gap_scaled": postprocess_gap / stress_scale,
        "reaction_force_balance_N": force_balance,
        "reaction_force_balance_scaled": force_balance / force_scale,
        "reaction_moment_balance_Nm": moment_balance,
        "reaction_moment_balance_scaled": moment_balance / moment_scale,
        "reported_equilibrium_force_N": reported_force,
        "reported_equilibrium_force_scaled": reported_force / force_scale,
        "reported_equilibrium_moment_Nm": reported_moment,
        "reported_equilibrium_moment_scaled": reported_moment / moment_scale,
    }


def measure_gradient(ny, thermal_binary, plane_binary):
    mesh = make_mesh(ny)
    fixed = supports_gradient(mesh)
    thermal = gradient_thermal(mesh, thermal_binary)
    temperature_error = max(
        abs(t - oracles.linear_temperature(x, y, REFERENCE_K, GX, GY))
        for (x, y), t in zip(mesh.points, thermal.temperature))
    expected_flux = (-CONDUCTIVITY * GX, -CONDUCTIVITY * GY)
    flux_error = max(
        max(abs(got - want) for got, want in zip(q, expected_flux))
        for q in thermal.flux)
    flux_scale = CONDUCTIVITY * math.hypot(GX, GY)
    level = counts(mesh, fixed)
    level["ny"] = ny
    level["nx"] = 2 * ny
    level["h_m"] = LENGTH / (2 * ny)
    level["thermal"] = {
        "iterations": thermal.iterations,
        "residual": thermal.residual,
        "method": thermal.method,
        "factor_bytes": thermal.factor_bytes,
        "max_temperature_error_K": temperature_error,
        "max_flux_error_W_m2": flux_error,
        "flux_error_scaled": flux_error / flux_scale,
        "energy_imbalance_W": thermal.energy["imbalance_W"],
    }
    results = {}
    for method, direct in (("cg", False), ("ldlt", True)):
        model = plane_model(mesh, "gradient", fixed)
        model.thermal_expansion(thermal, alpha=ALPHA, reference=REFERENCE_K,
                                unit="K")
        result = model.solve(binary=plane_binary, direct=direct)
        results[method] = result
        level[method] = gradient_metrics(mesh, result, fixed)
    u_scale = ALPHA * math.hypot(GX, GY) * LENGTH ** 2
    stress_scale = YOUNG * ALPHA * math.hypot(GX, GY) * HEIGHT
    force_scale = YOUNG * ALPHA * math.hypot(GX, GY) * THICKNESS * LENGTH * HEIGHT
    level["cg_ldlt"] = {
        "displacement_gap_scaled": max_diff(
            flatten_vectors(results["cg"].displacement),
            flatten_vectors(results["ldlt"].displacement)) / u_scale,
        "stress_gap_scaled": max_stress_diff(
            results["cg"].stress, results["ldlt"].stress) / stress_scale,
        "reaction_gap_scaled": max_diff(
            flatten_vectors(results["cg"].reaction),
            flatten_vectors(results["ldlt"].reaction)) / force_scale,
    }
    return level


def add_gradient_orders(levels):
    for coarse, fine in zip(levels, levels[1:]):
        fine["order_u"] = math.log2(
            coarse["cg"]["displacement_l2_relative"]
            / fine["cg"]["displacement_l2_relative"])
        fine["order_s"] = math.log2(
            coarse["cg"]["stress_l2_norm_Pa_m"]
            / fine["cg"]["stress_l2_norm_Pa_m"])


UNIT_VARIANTS = (
    {"label": "degC_reference_degC", "field_unit": "degC",
     "temperature": HOT_C, "reference": REFERENCE_C, "unit": "degC"},
    {"label": "degC_reference_K", "field_unit": "degC",
     "temperature": HOT_C, "reference": REFERENCE_K, "unit": "K"},
    {"label": "K_reference_degC", "field_unit": "K",
     "temperature": HOT_K, "reference": REFERENCE_C, "unit": "degC"},
    {"label": "K_default_K", "field_unit": "K",
     "temperature": HOT_K, "reference": REFERENCE_K, "unit": None},
)


def measure_units(ny, baseline, thermal_binary, plane_binary):
    mesh = make_mesh(ny)
    fixed = supports_uniform(mesh, "uniaxial")
    u_scale = ALPHA * abs(DELTA) * max(LENGTH, HEIGHT)
    sigma_scale = YOUNG * ALPHA * abs(DELTA) / (1.0 - POISSON)
    force_scale = sigma_scale * THICKNESS * max(LENGTH, HEIGHT)
    variants = []
    for spec in UNIT_VARIANTS:
        thermal = uniform_thermal(
            mesh, spec["temperature"], spec["field_unit"], thermal_binary)
        model = plane_model(mesh, "uniaxial", fixed)
        if spec["unit"] is None:
            model.thermal_expansion(thermal, alpha=ALPHA,
                                    reference=spec["reference"])
        else:
            model.thermal_expansion(thermal, alpha=ALPHA,
                                    reference=spec["reference"],
                                    unit=spec["unit"])
        result = model.solve(binary=plane_binary)
        expected_k = HOT_K
        temperature_error = max(
            abs(oracles.to_kelvin(t, thermal.temperature_unit) - expected_k)
            for t in thermal.temperature)
        variants.append({
            "label": spec["label"],
            "field_unit": spec["field_unit"],
            "reference_value": spec["reference"],
            "reference_unit": spec["unit"] if spec["unit"] is not None else "K",
            "temperature_error_K": temperature_error,
            "displacement_gap_scaled": max_diff(
                flatten_vectors(result.displacement),
                flatten_vectors(baseline.displacement)) / u_scale,
            "stress_gap_scaled": max_stress_diff(
                result.stress, baseline.stress) / sigma_scale,
            "reaction_gap_scaled": max_diff(
                flatten_vectors(result.reaction),
                flatten_vectors(baseline.reaction)) / force_scale,
        })
    return {"ny": ny, "variants": variants}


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


def thresholds():
    # The solver reports a signed energy imbalance.  The verdict compares its
    # absolute value.  The same 1e-9 W absolute limit is used for uniform and
    # gradient fields: measured values stay below 2.3e-14 W, while the gradient
    # exchanges tens of watts through its boundary.
    uniform = {
        "prescribed_error_scaled": 1e-12,
        "displacement_error_scaled": REL,
        "stress_error_scaled": REL,
        "von_mises_error_scaled": REL,
        "reaction_error_scaled": REL,
        "face_reaction_error_scaled": REL,
        "stress_postprocess_gap_scaled": 1e-8,
        "reaction_force_balance_scaled": BALANCE,
        "reaction_moment_balance_scaled": BALANCE,
        "reported_equilibrium_force_scaled": BALANCE,
        "reported_equilibrium_moment_scaled": BALANCE,
        "solver_residual": 1e-8,
        "thermal_temperature_error_K": 1e-7,
        "thermal_energy_imbalance_W": 1e-9,
        "cg_ldlt_displacement_gap_scaled": REL,
        "cg_ldlt_stress_gap_scaled": REL,
        "cg_ldlt_reaction_gap_scaled": REL,
    }
    gradient = {
        "prescribed_error_scaled": 1e-11,
        "stress_postprocess_gap_scaled": 1e-7,
        "reaction_force_balance_scaled": BALANCE,
        "reaction_moment_balance_scaled": BALANCE,
        "reported_equilibrium_force_scaled": BALANCE,
        "reported_equilibrium_moment_scaled": BALANCE,
        "solver_residual": 1e-8,
        "thermal_temperature_error_K": 1e-7,
        "thermal_flux_error_scaled": 1e-6,
        "thermal_energy_imbalance_W": 1e-9,
        "cg_ldlt_displacement_gap_scaled": REL,
        "cg_ldlt_stress_gap_scaled": REL,
        "cg_ldlt_reaction_gap_scaled": REL,
        "order_u_finest_min": GRADIENT_ORDER_U[0],
        "order_u_finest_max": GRADIENT_ORDER_U[1],
        "order_s_finest_min": GRADIENT_ORDER_S[0],
        "order_s_finest_max": GRADIENT_ORDER_S[1],
    }
    units = {
        "max_displacement_gap_scaled": REL,
        "max_stress_gap_scaled": REL,
        "max_reaction_gap_scaled": REL,
        "max_temperature_error_K": 1e-7,
    }
    return {"uniform": uniform, "gradient": gradient, "units": units}


def check_uniform(levels, limits, failures):
    for kind, data in levels.items():
        for level in data["levels"]:
            prefix = f"{kind}/ny={level['ny']}"
            for method in ("cg", "ldlt"):
                metrics = level[method]
                if metrics["residual"] > limits["solver_residual"]:
                    failures.append(f"{prefix}/{method}: solver residual")
                for key, limit in limits.items():
                    if key in ("solver_residual", "thermal_temperature_error_K",
                               "thermal_energy_imbalance_W"):
                        continue
                    if key.startswith("cg_ldlt_"):
                        continue
                    if metrics[key] > limit:
                        failures.append(
                            f"{prefix}/{method}: {key} = {metrics[key]:.3e} > {limit:.3e}")
            thermal = level["thermal"]
            for key, source in (("thermal_temperature_error_K", "temperature_error_K"),
                                ("thermal_energy_imbalance_W", "energy_imbalance_W")):
                value = (abs(thermal[source])
                         if key == "thermal_energy_imbalance_W" else thermal[source])
                if value > limits[key]:
                    failures.append(
                        f"{prefix}: {source} = {value:.3e} > {limits[key]:.3e}")
            for field in ("displacement_gap_scaled", "stress_gap_scaled",
                          "reaction_gap_scaled"):
                key = "cg_ldlt_" + field
                if level["cg_ldlt"][field] > limits[key]:
                    failures.append(
                        f"{prefix}: {key} = {level['cg_ldlt'][field]:.3e} > {limits[key]:.3e}")


def check_gradient(levels, limits, failures):
    for index, level in enumerate(levels):
        prefix = f"gradient/ny={level['ny']}"
        for method in ("cg", "ldlt"):
            metrics = level[method]
            if metrics["residual"] > limits["solver_residual"]:
                failures.append(f"{prefix}/{method}: solver residual")
            for key in ("prescribed_error_scaled",
                        "stress_postprocess_gap_scaled",
                        "reaction_force_balance_scaled",
                        "reaction_moment_balance_scaled",
                        "reported_equilibrium_force_scaled",
                        "reported_equilibrium_moment_scaled"):
                if metrics[key] > limits[key]:
                    failures.append(
                        f"{prefix}/{method}: {key} = {metrics[key]:.3e} > {limits[key]:.3e}")
        thermal = level["thermal"]
        for key, source in (("thermal_temperature_error_K", "max_temperature_error_K"),
                            ("thermal_flux_error_scaled", "flux_error_scaled"),
                            ("thermal_energy_imbalance_W", "energy_imbalance_W")):
            value = (abs(thermal[source])
                     if key == "thermal_energy_imbalance_W" else thermal[source])
            if value > limits[key]:
                failures.append(
                    f"{prefix}: {source} = {value:.3e} > {limits[key]:.3e}")
        for field in ("displacement_gap_scaled", "stress_gap_scaled",
                      "reaction_gap_scaled"):
            key = "cg_ldlt_" + field
            if level["cg_ldlt"][field] > limits[key]:
                failures.append(
                    f"{prefix}: {key} = {level['cg_ldlt'][field]:.3e} > {limits[key]:.3e}")
        if index:
            if level["order_u"] <= 0 or level["order_s"] <= 0:
                failures.append(f"{prefix}: non-positive observed order")
            if level["cg"]["displacement_l2_relative"] >= levels[index - 1]["cg"]["displacement_l2_relative"]:
                failures.append(f"{prefix}: displacement error did not decrease")
            if level["cg"]["stress_l2_norm_Pa_m"] >= levels[index - 1]["cg"]["stress_l2_norm_Pa_m"]:
                failures.append(f"{prefix}: stress norm did not decrease")
    finest = levels[-1]
    if not (limits["order_u_finest_min"] <= finest["order_u"]
            <= limits["order_u_finest_max"]):
        failures.append(
            f"gradient: finest displacement order {finest['order_u']:.6f} outside bounds")
    if not (limits["order_s_finest_min"] <= finest["order_s"]
            <= limits["order_s_finest_max"]):
        failures.append(
            f"gradient: finest stress order {finest['order_s']:.6f} outside bounds")


def check_units(groups, limits, failures):
    for group in groups:
        for variant in group["variants"]:
            prefix = f"units/ny={group['ny']}/{variant['label']}"
            for key, source in (
                ("max_displacement_gap_scaled", "displacement_gap_scaled"),
                ("max_stress_gap_scaled", "stress_gap_scaled"),
                ("max_reaction_gap_scaled", "reaction_gap_scaled"),
                ("max_temperature_error_K", "temperature_error_K"),
            ):
                if variant[source] > limits[key]:
                    failures.append(
                        f"{prefix}: {source} = {variant[source]:.3e} > {limits[key]:.3e}")


def summary_max(values, path):
    """Largest finite value found under one repeated field name."""
    result = 0.0
    for case in values.values():
        for level in case["levels"]:
            if path.startswith("cg_ldlt/"):
                result = max(result, level["cg_ldlt"][path.split("/", 1)[1]])
            elif path.startswith("thermal/"):
                result = max(result, level["thermal"][path.split("/", 1)[1]])
            else:
                method, field = path.split("/", 1)
                result = max(result, level[method][field])
    return result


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

    uniform = {}
    for kind in ("free", "uniaxial", "biaxial"):
        levels = []
        for ny in LEVELS:
            level = measure_uniform(kind, ny, thermal_binary, plane_binary)
            levels.append(level)
            print(f"{kind} ny={ny} free={level['free_dofs']} "
                  f"u={level['cg']['displacement_error_scaled']:.3e} "
                  f"s={level['cg']['stress_error_scaled']:.3e}", file=sys.stderr)
        uniform[kind] = {"levels": levels}

    gradient_levels = []
    for ny in LEVELS:
        level = measure_gradient(ny, thermal_binary, plane_binary)
        gradient_levels.append(level)
    add_gradient_orders(gradient_levels)
    for level in gradient_levels:
        print(f"gradient ny={level['ny']} free={level['free_dofs']} "
              f"u={level['cg']['displacement_l2_relative']:.3e} "
              f"order={level.get('order_u')}", file=sys.stderr)

    unit_groups = []
    for ny in LEVELS:
        mesh = make_mesh(ny)
        fixed = supports_uniform(mesh, "uniaxial")
        thermal = uniform_thermal(mesh, HOT_K, "K", thermal_binary)
        model = plane_model(mesh, "uniaxial", fixed)
        model.thermal_expansion(thermal, alpha=ALPHA, reference=REFERENCE_K,
                                unit="K")
        baseline = model.solve(binary=plane_binary)
        unit_groups.append(measure_units(ny, baseline, thermal_binary, plane_binary))

    unit_gaps = {
        "max_displacement_gap_scaled": max(
            v["displacement_gap_scaled"] for g in unit_groups for v in g["variants"]),
        "max_stress_gap_scaled": max(
            v["stress_gap_scaled"] for g in unit_groups for v in g["variants"]),
        "max_reaction_gap_scaled": max(
            v["reaction_gap_scaled"] for g in unit_groups for v in g["variants"]),
        "max_temperature_error_K": max(
            v["temperature_error_K"] for g in unit_groups for v in g["variants"]),
        "levels": unit_groups,
    }

    limits = thresholds()
    failures = []
    check_uniform(uniform, limits["uniform"], failures)
    check_gradient(gradient_levels, limits["gradient"], failures)
    check_units(unit_groups, limits["units"], failures)

    uniform_summary = {
        "max_displacement_error_scaled": summary_max(uniform, "cg/displacement_error_scaled"),
        "max_stress_error_scaled": summary_max(uniform, "cg/stress_error_scaled"),
        "max_reaction_error_scaled": summary_max(uniform, "cg/reaction_error_scaled"),
        "max_face_reaction_N": summary_max(uniform, "cg/max_face_reaction_N"),
        "max_face_reaction_error_scaled": summary_max(uniform, "cg/face_reaction_error_scaled"),
        "max_reaction_force_balance_scaled": summary_max(uniform, "cg/reaction_force_balance_scaled"),
        "max_reaction_moment_balance_scaled": summary_max(uniform, "cg/reaction_moment_balance_scaled"),
        "max_reported_equilibrium_force_scaled": summary_max(
            uniform, "cg/reported_equilibrium_force_scaled"),
        "max_reported_equilibrium_moment_scaled": summary_max(
            uniform, "cg/reported_equilibrium_moment_scaled"),
        "max_ldlt_displacement_error_scaled": summary_max(
            uniform, "ldlt/displacement_error_scaled"),
        "max_ldlt_stress_error_scaled": summary_max(uniform, "ldlt/stress_error_scaled"),
        "max_ldlt_reaction_error_scaled": summary_max(uniform, "ldlt/reaction_error_scaled"),
        "max_cg_ldlt_displacement_gap_scaled": summary_max(
            uniform, "cg_ldlt/displacement_gap_scaled"),
        "max_cg_ldlt_stress_gap_scaled": summary_max(
            uniform, "cg_ldlt/stress_gap_scaled"),
        "max_cg_ldlt_reaction_gap_scaled": summary_max(
            uniform, "cg_ldlt/reaction_gap_scaled"),
        "max_thermal_temperature_error_K": max(
            level["thermal"]["temperature_error_K"]
            for case in uniform.values() for level in case["levels"]),
        "max_thermal_energy_imbalance_W": max(
            abs(level["thermal"]["energy_imbalance_W"])
            for case in uniform.values() for level in case["levels"]),
    }

    report = {
        "case": {
            "name": "steady conduction coupled to plane-stress T3 thermoelasticity",
            "length_m": LENGTH,
            "height_m": HEIGHT,
            "thickness_m": THICKNESS,
            "young_Pa": YOUNG,
            "poisson": POISSON,
            "alpha_per_K": ALPHA,
            "conductivity_W_mK": CONDUCTIVITY,
            "reference_K": REFERENCE_K,
            "hot_K": HOT_K,
            "delta_T_K": DELTA,
            "gx_K_m": GX,
            "gy_K_m": GY,
            "levels_ny": list(LEVELS),
            "level_count": len(LEVELS),
            "mesh": "structured rectangle, nx = 2 ny, square triangles",
            "supports": {
                "free": "ux = uy = 0 at (0, 0), uy = 0 at (L, 0)",
                "uniaxial": "ux = 0 on xmin and xmax, uy = 0 at (0, 0)",
                "biaxial": "ux = uy = 0 on the whole boundary",
                "gradient": "ux = uy = 0 at (0, 0), uy = -alpha gy L^2 / 2 at (L, 0)",
            },
        },
        "environment": environment(plane_binary, thermal_binary),
        "thresholds": limits,
        "free": uniform["free"],
        "uniaxial": uniform["uniaxial"],
        "biaxial": uniform["biaxial"],
        "uniform_summary": uniform_summary,
        "gradient": {"levels": gradient_levels},
        "unit_checks": unit_gaps,
        "failures": failures,
        "passed": not failures,
    }
    if not finite(report):
        print("non-finite value in report", file=sys.stderr)
        return 1
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text, end="")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
