"""2D cantilever frame: static, modal, buckling, transient and harmonic.

The pure-Python Euler-Bernoulli frame solvers need no compiled binaries.
Results are compared with closed-form beam references.

    python3 frame_analysis.py
"""

import math

import catory

E = 210e9
A = 0.01
I = 1e-4
RHO = 7850.0
L = 2.0
P = 1000.0
N = 8

nodes = [(L * index / N, 0.0) for index in range(N + 1)]
fixed = [(0, "x"), (0, "y"), (0, "rz")]
static_members = [
    catory.FrameMember2D(index, index + 1, E, A, I)
    for index in range(N)
]
modal_members = [
    catory.FrameModalMember2D(index, index + 1, E, A, I, RHO)
    for index in range(N)
]

# Static tip load: cubic Hermite elements reproduce the beam solution.
static = catory.solve_frame_2d(
    nodes, static_members, fixed_dofs=fixed,
    nodal_forces={(N, "y"): P})
tip = static.displacements[N][1]
exact_tip = P * L ** 3 / (3.0 * E * I)
print("2D cantilever frame, 8 elements")
print(
    f"Static tip deflection: {tip:.6e} m "
    f"(Euler-Bernoulli {exact_tip:.6e} m, "
    f"rel error {abs(tip / exact_tip - 1.0):.3e})")

# Free vibration: first bending frequency from the beam characteristic root.
modal = catory.solve_frame_modal_2d(
    nodes, modal_members, fixed_dofs=fixed, n_modes=2)
first_mode = modal.modes[0]
beta_l = 1.875104068711961
exact_f1 = (
    beta_l ** 2 / (2.0 * math.pi * L ** 2)
    * math.sqrt(E * I / (RHO * A)))
f1 = first_mode.frequency_hz
print(
    f"First natural frequency: {f1:.6f} Hz "
    f"(Euler-Bernoulli {exact_f1:.6f} Hz, "
    f"rel error {abs(f1 / exact_f1 - 1.0):.3e})")

# Euler buckling of the clamped-free column under a unit compressive tip load.
buckling = catory.solve_frame_buckling_2d(
    nodes, static_members, fixed_dofs=fixed,
    nodal_forces={(N, "x"): -1.0}, n_modes=1)
load_factor = buckling.modes[0].load_factor
exact_euler = math.pi ** 2 * E * I / (4.0 * L ** 2)
print(
    f"First Euler buckling load factor: {load_factor:.6e} N "
    f"(Euler {exact_euler:.6e} N, "
    f"rel error {abs(load_factor / exact_euler - 1.0):.3e})")

# Free vibration from the first mode shape: energy must be conserved.
amplitude = 0.01
largest = max(
    abs(value) for row in first_mode.displacements for value in row)
scale = amplitude / largest
axes = ("x", "y", "rz")
initial = {
    (node, axes[axis]): scale * first_mode.displacements[node][axis]
    for node in range(len(nodes)) for axis in range(3)
}
dt = 2.0 * math.pi / first_mode.omega_rad_s / 200.0
dynamics = catory.solve_frame_dynamics_2d(
    nodes, modal_members, fixed_dofs=fixed, dt_s=dt, n_steps=200,
    initial_displacements=initial)
initial_energy = dynamics.steps[0].total_energy_J
energy_drift = max(
    abs(step.total_energy_J - initial_energy) / initial_energy
    for step in dynamics.steps)
print(
    f"Free-vibration energy drift (200 Newmark steps): "
    f"{energy_drift:.3e}")

# Harmonic tip excitation with structural damping eta: at f1 the response
# is amplified by approximately 1 / eta over the static compliance.
eta = 0.02
force = 1.0
frequencies = [0.0, 0.5 * f1, f1, 1.5 * f1]
harmonic = catory.solve_frame_harmonic_2d(
    nodes, modal_members, fixed_dofs=fixed,
    frequencies_Hz=frequencies, nodal_forces={(N, "y"): force},
    structural_damping=eta)
static_harmonic = harmonic.steps[0].amplitudes[N][1]
peak = max(step.amplitudes[N][1] for step in harmonic.steps)
amplification = peak / static_harmonic
print(
    f"Harmonic static tip amplitude: {static_harmonic:.6e} m "
    f"(unit-load Euler-Bernoulli "
    f"{force * L ** 3 / (3.0 * E * I):.6e} m)")
print(
    f"Harmonic resonance amplification: {amplification:.6f} "
    f"(1/eta = {1.0 / eta:.6f})")

import sys

if len(sys.argv) > 1:
    from pathlib import Path
    import xml.etree.ElementTree as ET

    vtk = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1",
                     byte_order="LittleEndian")
    grid = ET.SubElement(vtk, "UnstructuredGrid")
    piece = ET.SubElement(grid, "Piece", NumberOfPoints=str(len(nodes)),
                          NumberOfCells=str(len(static_members)))
    pts = ET.SubElement(piece, "Points")
    ET.SubElement(pts, "DataArray", type="Float64", NumberOfComponents="3",
                  format="ascii").text = " ".join(
        f"{x!r} {y!r} 0.0" for x, y in nodes)
    cells_el = ET.SubElement(piece, "Cells")
    ET.SubElement(cells_el, "DataArray", type="Int32", Name="connectivity",
                  format="ascii").text = " ".join(
        f"{m.node_i} {m.node_j}" for m in static_members)
    ET.SubElement(cells_el, "DataArray", type="Int32", Name="offsets",
                  format="ascii").text = " ".join(
        str(2 * (i + 1)) for i in range(len(static_members)))
    ET.SubElement(cells_el, "DataArray", type="UInt8", Name="types",
                  format="ascii").text = " ".join(
        "3" for _ in static_members)
    pdata = ET.SubElement(piece, "PointData")
    ET.SubElement(pdata, "DataArray", type="Float64", Name="displacement_m",
                  NumberOfComponents="3", format="ascii").text = " ".join(
        f"{u[0]!r} {u[1]!r} 0.0" for u in static.displacements)
    cdata = ET.SubElement(piece, "CellData")
    ET.SubElement(cdata, "DataArray", type="Float64", Name="axial_force_N",
                  format="ascii").text = " ".join(
        f"{ef.axial_i_N!r}" for ef in static.element_forces)
    ET.SubElement(cdata, "DataArray", type="Float64", Name="shear_force_N",
                  format="ascii").text = " ".join(
        f"{ef.shear_i_N!r}" for ef in static.element_forces)
    ET.ElementTree(vtk).write(
        Path(sys.argv[1]), encoding="utf-8", xml_declaration=True)
