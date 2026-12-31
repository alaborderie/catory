"""Quadratic elements T6/Q8/T10: patch tests, bending, vibration and heat.

Promotion helpers build quadratic meshes from the linear catory meshes, and
the pure-Python quadratic solvers are checked against exact references.

    python3 quadratic_continuum.py
"""

import math

import catory


def quadratic_temperature(x, y):
    return 300.0 + 2.0 * x - 3.0 * y + 4.0 * x * x - 2.0 * x * y + 5.0 * y * y


# --- T6 thermal quadratic patch: exact reproduction of a quadratic field ---
t6_patch = catory.t3_to_t6(catory.rectangle(1.0, 1.0, 2, 2))
k_patch = 3.7
fixed_patch = {
    node: quadratic_temperature(x, y)
    for node, (x, y) in enumerate(t6_patch.points)
    if (abs(x) < 1e-12 or abs(x - 1.0) < 1e-12
        or abs(y) < 1e-12 or abs(y - 1.0) < 1e-12)
}
t6_thermal = catory.solve_thermal_t6(
    t6_patch, conductivity_W_mK=k_patch, thickness_m=0.25,
    fixed_temperatures_K=fixed_patch, heat_source_W_m3=-18.0 * k_patch)
t6_patch_error = max(
    abs(value - quadratic_temperature(*point))
    for value, point in zip(t6_thermal.temperatures_K, t6_patch.points))
print(
    f"T6 quadratic thermal patch ({t6_thermal.n_nodes} nodes, "
    f"{t6_thermal.n_elements} elements): max error "
    f"{t6_patch_error:.3e} K")

# --- Q8 thermal quadratic patch ---
q8_patch = catory.q4_to_q8(catory.rectangle_q4(1.0, 1.0, 2, 2))
fixed_patch8 = {
    node: quadratic_temperature(x, y)
    for node, (x, y) in enumerate(q8_patch.points)
    if (abs(x) < 1e-12 or abs(x - 1.0) < 1e-12
        or abs(y) < 1e-12 or abs(y - 1.0) < 1e-12)
}
q8_thermal = catory.solve_thermal_q8(
    q8_patch, conductivity_W_mK=k_patch, thickness_m=0.25,
    fixed_temperatures_K=fixed_patch8, heat_source_W_m3=-18.0 * k_patch)
q8_patch_error = max(
    abs(value - quadratic_temperature(*point))
    for value, point in zip(q8_thermal.temperatures_K, q8_patch.points))
print(
    f"Q8 quadratic thermal patch ({q8_thermal.n_nodes} nodes, "
    f"{q8_thermal.n_elements} elements): max error "
    f"{q8_patch_error:.3e} K")

# --- Q8 cantilever bending against the Timoshenko beam reference ---
E, nu = 210e9, 0.3
length, height, load = 4.0, 1.0, 100.0
inertia = height ** 3 / 12.0
area = height
shear_modulus = E / (2.0 * (1.0 + nu))
bending = load * length ** 3 / (3.0 * E * inertia)
shear = load * length / ((5.0 / 6.0) * shear_modulus * area)
timoshenko = bending + shear
euler_bernoulli = bending

cant_mesh = catory.q4_to_q8(catory.rectangle_q4(length, height, 4, 1))
left = sorted(
    (node for node, (x, _) in enumerate(cant_mesh.points)
     if abs(x) <= 1e-12),
    key=lambda node: cant_mesh.points[node][1])
fixed_cant = {(node, "x"): 0.0 for node in left}
pin = min(left, key=lambda node: abs(cant_mesh.points[node][1] - height / 2.0))
fixed_cant[(pin, "y")] = 0.0
right = sorted(
    (node for node, (x, _) in enumerate(cant_mesh.points)
     if abs(x - length) <= 1e-12),
    key=lambda node: cant_mesh.points[node][1])
weights = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
forces_cant = {
    (node, "y"): -load * weight for node, weight in zip(right, weights)}
cant = catory.solve_q8(
    cant_mesh, young_Pa=E, poisson=nu,
    fixed_dofs=fixed_cant, nodal_forces=forces_cant)
tip_node = min(right, key=lambda node: abs(
    cant_mesh.points[node][1] - height / 2.0))
tip = abs(cant.displacements[tip_node][1])
print(
    f"Q8 cantilever bending tip deflection: {tip:.6e} m "
    f"(Timoshenko {timoshenko:.6e} m, "
    f"rel error {abs(tip / timoshenko - 1.0):.3e}; "
    f"Euler-Bernoulli {euler_bernoulli:.6e} m)")

# --- Q8 modal analysis: fixed-free bar first axial frequency ---
bar_mesh = catory.q4_to_q8(catory.rectangle_q4(1.0, 0.1, 6, 1))
bar_fixed = [(node, "y") for node in range(len(bar_mesh.points))]
bar_fixed += [
    (node, "x") for node, (x, _) in enumerate(bar_mesh.points)
    if abs(x) <= 1e-15]
rho = 7850.0
modal = catory.solve_modal_q8(
    bar_mesh, young_Pa=E, poisson=0.0, density_kg_m3=rho,
    thickness_m=0.01, fixed_dofs=bar_fixed, n_modes=2)
f1 = modal.modes[0].frequency_Hz
f1_exact = math.sqrt(E / rho) / (4.0 * 1.0)
print(
    f"Q8 bar first axial frequency: {f1:.6f} Hz "
    f"(analytic {f1_exact:.6f} Hz, "
    f"rel error {abs(f1 / f1_exact - 1.0):.3e})")

# --- T6 Euler buckling of a clamped-free column ---
col_length, col_height, thickness = 1.0, 0.05, 0.01
P_ref = 1000.0
col_mesh = catory.t3_to_t6(
    catory.rectangle(col_length, col_height, 4, 1))
clamp = [
    (node, axis)
    for node, (x, _) in enumerate(col_mesh.points)
    if abs(x) <= 1e-12 for axis in ("x", "y")]
right_y = sorted({
    y for x, y in col_mesh.points if abs(x - col_length) <= 1e-12})
edge_weights = {right_y[0]: 1.0 / 6.0, right_y[1]: 2.0 / 3.0,
                right_y[2]: 1.0 / 6.0}
tip_forces = {
    (node, "x"): -P_ref * edge_weights[y]
    for node, (x, y) in enumerate(col_mesh.points)
    if abs(x - col_length) <= 1e-12}
buckling = catory.solve_buckling_t6(
    col_mesh, young_Pa=E, poisson=0.0, thickness_m=thickness,
    fixed_dofs=clamp, nodal_forces=tip_forces, n_modes=1)
euler_load = (
    math.pi ** 2 * E * (thickness * col_height ** 3 / 12.0)
    / (4.0 * col_length ** 2))
buckling_load = buckling.modes[0].load_factor * P_ref
print(
    f"T6 Euler buckling load: {buckling_load:.6e} N "
    f"(analytic {euler_load:.6e} N, "
    f"rel error {abs(buckling_load / euler_load - 1.0):.3e})")

# --- T6 and Q8 thermal walls with uniform volumetric heating ---
wall_length, wall_height = 2.0, 1.0
conductivity, wall_thickness, source = 2.5, 0.4, 120.0
total_power = source * wall_length * wall_height * wall_thickness
t6_wall_mesh = catory.t3_to_t6(
    catory.rectangle(wall_length, wall_height, 4, 1))
fixed_t6_wall = {
    node: 0.0
    for node, (x, _) in enumerate(t6_wall_mesh.points)
    if abs(x) < 1e-12 or abs(x - wall_length) < 1e-12}
t6_wall = catory.solve_thermal_t6(
    t6_wall_mesh, conductivity_W_mK=conductivity,
    thickness_m=wall_thickness, fixed_temperatures_K=fixed_t6_wall,
    heat_source_W_m3=source)
t6_temp_error = max(
    abs(value - source * x * (wall_length - x) / (2.0 * conductivity))
    for value, (x, _) in zip(t6_wall.temperatures_K, t6_wall_mesh.points))
t6_reaction = math.fsum(t6_wall.nodal_heat_reactions_W)

q8_wall_mesh = catory.q4_to_q8(
    catory.rectangle_q4(wall_length, wall_height, 4, 1))
fixed_q8_wall = {
    node: 0.0
    for node, (x, _) in enumerate(q8_wall_mesh.points)
    if abs(x) < 1e-12 or abs(x - wall_length) < 1e-12}
q8_wall = catory.solve_thermal_q8(
    q8_wall_mesh, conductivity_W_mK=conductivity,
    thickness_m=wall_thickness, fixed_temperatures_K=fixed_q8_wall,
    heat_source_W_m3=source)
q8_temp_error = max(
    abs(value - source * x * (wall_length - x) / (2.0 * conductivity))
    for value, (x, _) in zip(q8_wall.temperatures_K, q8_wall_mesh.points))
q8_reaction = math.fsum(q8_wall.nodal_heat_reactions_W)

print(
    f"T6 thermal wall: max temperature error {t6_temp_error:.3e} K, "
    f"heat balance error {t6_wall.heat_balance_error_W:.3e} W, "
    f"reactions {t6_reaction:.6f} W (exact {-total_power:.6f} W)")
print(
    f"Q8 thermal wall: max temperature error {q8_temp_error:.3e} K, "
    f"heat balance error {q8_wall.heat_balance_error_W:.3e} W, "
    f"reactions {q8_reaction:.6f} W (exact {-total_power:.6f} W)")

# --- T4 to T10 promotion and linear elasticity patch test ---
t4 = catory.box(2.0, 0.5, 0.5, 1, 1, 1)
t10 = catory.t4_to_t10(t4)
t10_bounds = ((0.0, 2.0), (0.0, 0.5), (0.0, 0.5))
strain = 1e-4
t10_E, t10_nu = 1000.0, 0.3
fixed_t10 = {}
for node, point in enumerate(t10.points):
    if any(abs(value - low) <= 1e-12 or abs(value - high) <= 1e-12
           for value, (low, high) in zip(point, t10_bounds)):
        x, y, z = point
        fixed_t10[(node, "x")] = strain * x
        fixed_t10[(node, "y")] = -t10_nu * strain * y
        fixed_t10[(node, "z")] = -t10_nu * strain * z
t10_result = catory.solve_t10(
    t10, young_Pa=t10_E, poisson=t10_nu, fixed_dofs=fixed_t10)
t10_displacement_error = 0.0
for node, point in enumerate(t10.points):
    expected = (
        strain * point[0],
        -t10_nu * strain * point[1],
        -t10_nu * strain * point[2])
    for got, want in zip(t10_result.displacements[node], expected):
        t10_displacement_error = max(
            t10_displacement_error, abs(got - want))
expected_sxx = t10_E * strain
t10_stress_error = max(
    abs(row[0] - expected_sxx)
    for row in t10_result.element_stresses_Pa)
print(
    f"T4 -> T10 promotion ({len(t4.points)} -> {len(t10.points)} nodes, "
    f"{len(t10.cells)} elements): uniaxial patch displacement error "
    f"{t10_displacement_error:.3e} m, stress error "
    f"{t10_stress_error:.3e} Pa")

import sys

if len(sys.argv) > 1:
    t10_result.write_vtu(t10, sys.argv[1])
