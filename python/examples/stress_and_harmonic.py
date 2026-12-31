"""Q4 stress post-processing, 2D harmonic FRF and 3D H8 conduction.

Uses only Catory's pure-Python solvers.

    python3 stress_and_harmonic.py
"""

import math

import catory

# --- Q4 uniaxial tension patch with principal and nodal stress recovery ---
E, nu = 210e9, 0.3
stress, thickness = 1.0e6, 2.0
length, height = 1.0, 1.0
mesh_q4 = catory.rectangle_q4(length, height, 1, 2)
fixed_q4 = {}
for node, (x, _) in enumerate(mesh_q4.points):
    if abs(x) <= 1e-12:
        fixed_q4[(node, "x")] = 0.0
fixed_q4[(0, "y")] = 0.0
total = stress * thickness * height
right = sorted(
    (node for node, (x, _) in enumerate(mesh_q4.points)
     if abs(x - length) <= 1e-12),
    key=lambda node: mesh_q4.points[node][1])
weights = (0.25, 0.5, 0.25)
forces_q4 = {
    (node, "x"): total * weight for node, weight in zip(right, weights)}
q4 = catory.solve_q4(
    mesh_q4, young_Pa=E, poisson=nu, thickness_m=thickness,
    plane_strain=False, fixed_dofs=fixed_q4, nodal_forces=forces_q4)
tip_x = max(q4.displacements[node][0] for node in right)
expected_tip = stress / E * length
principal = catory.element_principal_stresses(q4)
max_sigma1 = max(item.sigma_1_Pa for item in principal)
max_von_mises = max(item.von_mises_Pa for item in principal)

# Nodal averaging is defined on quadratic T6/T10 and linear T3/T4 meshes;
# exercise it on the same uniform-stress patch using a T6 quadratic mesh
# with the exact boundary displacement field.
mesh_t6 = catory.t3_to_t6(catory.rectangle(length, height, 2, 2))
strain_t6 = stress / E
fixed_t6 = {}
for node, (x, y) in enumerate(mesh_t6.points):
    if (abs(x) <= 1e-12 or abs(x - length) <= 1e-12
            or abs(y) <= 1e-12 or abs(y - height) <= 1e-12):
        fixed_t6[(node, "x")] = strain_t6 * x
        fixed_t6[(node, "y")] = -nu * strain_t6 * y
t6 = catory.solve_t6(
    mesh_t6, young_Pa=E, poisson=nu, thickness_m=thickness,
    plane_strain=False, fixed_dofs=fixed_t6)
averaged = catory.nodal_stress_average(mesh_t6, t6.element_stresses_Pa)
average_error = max(
    max(abs(row[0] - stress), abs(row[1]), abs(row[2]))
    for row in averaged)
print("Q4 uniaxial tension patch")
print(
    f"Q4 tip elongation: {tip_x:.6e} m "
    f"(exact {expected_tip:.6e} m, "
    f"rel error {abs(tip_x / expected_tip - 1.0):.3e})")
print(
    f"Q4 element principal stress sigma_1: {max_sigma1:.6e} Pa, "
    f"von Mises {max_von_mises:.6e} Pa "
    f"(exact {stress:.6e} Pa)")
print(
    f"T6 nodal stress average ({len(averaged)} nodes): max component "
    f"deviation from [sigma, 0, 0] {average_error:.3e} Pa")

# --- 2D harmonic bar: static limit, modal frequency and resonance ---
bar_E, bar_rho = 210e9, 7850.0
bar_length, bar_height, bar_thickness = 1.0, 0.01, 1.0
bar_mesh = catory.rectangle(bar_length, bar_height, 10, 1)
bar_fixed = [(node, "y") for node in range(len(bar_mesh.points))]
bar_fixed += [
    (node, "x") for node, (x, _) in enumerate(bar_mesh.points)
    if abs(x) <= 1e-15]
bar_modal = catory.solve_modal_2d(
    bar_mesh, young_Pa=bar_E, poisson=0.0, density_kg_m3=bar_rho,
    thickness_m=bar_thickness, fixed_dofs=bar_fixed, n_modes=1)
f_bar = bar_modal.modes[0].frequency_hz
tip_nodes = [
    node for node, (x, _) in enumerate(bar_mesh.points)
    if abs(x - bar_length) <= 1e-12]
force_each = 1.0 / len(tip_nodes)
eta = 0.05
harmonic = catory.solve_harmonic_2d(
    bar_mesh, young_Pa=bar_E, poisson=0.0, density_kg_m3=bar_rho,
    thickness_m=bar_thickness, fixed_dofs=bar_fixed,
    nodal_forces_real={(node, "x"): force_each for node in tip_nodes},
    frequencies_Hz=[0.0, 0.5 * f_bar, f_bar, 1.5 * f_bar],
    structural_damping=eta)
static_step, below, peak, above = harmonic.steps
static_amplitude = complex(
    static_step.displacements_real[tip_nodes[0]][0],
    static_step.displacements_imag[tip_nodes[0]][0]).real
bar_area = bar_height * bar_thickness
bar_static_exact = 1.0 * bar_length / (bar_E * bar_area)
peak_amplitude = peak.max_amplitude_m
amplification = peak_amplitude / abs(static_amplitude)
resonance_phase = math.degrees(math.atan2(
    peak.displacements_imag[tip_nodes[0]][0],
    peak.displacements_real[tip_nodes[0]][0]))
print("2D harmonic bar")
print(
    f"Bar modal frequency: {f_bar:.6f} Hz "
    f"(analytic {math.sqrt(bar_E / bar_rho) / (4.0 * bar_length):.6f} Hz)")
print(
    f"Harmonic static tip displacement: {static_amplitude:.6e} m "
    f"(bar theory {bar_static_exact:.6e} m, "
    f"rel error {abs(static_amplitude / bar_static_exact - 1.0):.3e})")
print(
    f"Harmonic resonance amplification: {amplification:.6f} "
    f"(1/eta = {1.0 / eta:.6f}), phase {resonance_phase:.3f} deg; "
    f"peak exceeds neighbours: {peak_amplitude > below.max_amplitude_m and peak_amplitude > above.max_amplitude_m}")

# --- 3D H8 steady conduction with uniform heating ---
h8_length, h8_width, h8_height = 1.0, 0.5, 0.5
h8_k, h8_source, h8_T0 = 10.0, 1000.0, 300.0
h8_mesh = catory.box_h8(h8_length, h8_width, h8_height, 4, 1, 1)
h8_fixed = {
    node: h8_T0
    for node, (x, _y, _z) in enumerate(h8_mesh.points)
    if abs(x) <= 1e-12 or abs(x - h8_length) <= 1e-12}
h8 = catory.solve_thermal_h8(
    h8_mesh, conductivity_W_mK=h8_k, fixed_temperatures_K=h8_fixed,
    heat_source_W_m3=h8_source)
h8_error = max(
    abs(value - (h8_T0 + h8_source * x * (h8_length - x) / (2.0 * h8_k)))
    for value, (x, _y, _z) in zip(h8.temperatures_K, h8_mesh.points))
mid = min(
    range(len(h8_mesh.points)),
    key=lambda node: abs(h8_mesh.points[node][0] - 0.5 * h8_length))
mid_exact = h8_T0 + h8_source * h8_length ** 2 / (8.0 * h8_k)
h8_power = h8_source * h8_length * h8_width * h8_height
print("3D H8 thermal wall")
print(
    f"H8 max temperature error: {h8_error:.3e} K; "
    f"midpoint {h8.temperatures_K[mid]:.6f} K "
    f"(exact {mid_exact:.6f} K)")
print(
    f"H8 reaction power: {math.fsum(h8.reactions_W):.6f} W "
    f"(exact {-h8_power:.6f} W), "
    f"energy balance error {h8.energy_balance_W:.3e} W")

import sys

if len(sys.argv) > 1:
    h8.write_vtu(h8_mesh, sys.argv[1])
