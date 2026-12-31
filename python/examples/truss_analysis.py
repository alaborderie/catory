"""2D and 3D pin-jointed trusses: static, modal, buckling, dynamics, FRF.

All computations use Catory's pure-Python truss solvers.

    python3 truss_analysis.py
"""

import math

import catory

E = 210e9
A = 0.01
RHO = 7850.0
P = 1000.0

# 2D 8-3-5 triangular truss (pin, roller, apex load).
nodes2 = [(0.0, 0.0), (8.0, 0.0), (4.0, 3.0)]
members2 = [
    catory.TrussMember(0, 1, E, A),
    catory.TrussMember(0, 2, E, A),
    catory.TrussMember(1, 2, E, A),
]
fixed2 = [(0, "x"), (0, "y"), (1, "y")]
static2 = catory.solve_truss_2d(
    nodes2, members2, fixed_dofs=fixed2, nodal_forces={(2, "y"): -P})
axial = [element.axial_force_N for element in static2.element_forces]
exact_base = 2.0 * P / 3.0
exact_diagonal = -5.0 * P / 6.0
print("2D triangular truss (8-3-5)")
print(
    f"Static axial forces: base {axial[0]:.6f} N, "
    f"diagonals {axial[1]:.6f} N / {axial[2]:.6f} N "
    f"(exact {exact_base:.6f} N, {exact_diagonal:.6f} N; "
    f"max rel error {max(abs(axial[0] / exact_base - 1.0), abs(axial[1] / exact_diagonal - 1.0), abs(axial[2] / exact_diagonal - 1.0)):.3e})")
print(f"2D static equilibrium residual: {static2.relative_residual:.3e}")

# 3D symmetric tripod: three fixed base nodes and one loaded apex.
radius, height = 1.0, 2.0
leg = (radius * radius + height * height) ** 0.5
nodes3 = [
    (radius, 0.0, 0.0),
    (-0.5 * radius, 0.5 * 3.0 ** 0.5 * radius, 0.0),
    (-0.5 * radius, -0.5 * 3.0 ** 0.5 * radius, 0.0),
    (0.0, 0.0, height),
]
fixed3 = [(node, axis) for node in range(3) for axis in ("x", "y", "z")]
static_members3 = [catory.TrussMember(k, 3, E, A) for k in range(3)]
modal_members3 = [
    catory.TrussModalMember(k, 3, E, A, RHO) for k in range(3)
]

F_static = 1000.0
static3_members = static_members3
result3 = catory.solve_truss_3d(
    nodes3, static3_members, fixed_dofs=fixed3,
    nodal_forces={(3, "z"): -F_static})
w = result3.displacements[3][2]
exact_w = -F_static * leg ** 3 / (3.0 * E * A * height ** 2)
exact_axial = -F_static * leg / (3.0 * height)

# First free-vibration mode with the consistent mass matrix.
modal3 = catory.solve_truss_modal_3d(
    nodes3, modal_members3, fixed_dofs=fixed3, n_modes=3)
mode1 = modal3.modes[0]
omega_exact = (
    3.0 * E * radius ** 2 / (2.0 * RHO * leg ** 4)) ** 0.5
f_exact = omega_exact / (2.0 * math.pi)

# Linear buckling of the same tripod under a compressive apex load.
F_buck = 1.0e5
buckling3 = catory.solve_truss_buckling_3d(
    nodes3, static_members3, fixed_dofs=fixed3,
    nodal_forces={(3, "z"): -F_buck}, n_modes=3)
factor = buckling3.modes[0].load_factor
factor_exact = (
    3.0 * E * A * radius ** 2 * height
    / (F_buck * leg * (leg * leg + height * height)))

# Free vibration from the first mode shape: Newmark energy conservation.
amplitude = 0.001
largest = max(
    abs(value) for row in mode1.displacements for value in row)
scale = amplitude / largest
axes = ("x", "y", "z")
initial3 = {
    (node, axes[axis]): scale * mode1.displacements[node][axis]
    for node in range(len(nodes3)) for axis in range(3)
}
dt = 2.0 * math.pi / mode1.angular_frequency_rad_s / 100.0
dynamics3 = catory.solve_truss_dynamics_3d(
    nodes3, modal_members3, fixed_dofs=fixed3, dt_s=dt, n_steps=100,
    initial_displacements=initial3)
energy0 = dynamics3.steps[0].total_energy_J
energy_drift = max(
    abs(step.total_energy_J - energy0) / energy0
    for step in dynamics3.steps)

# 3D harmonic FRF: the zero-frequency step must equal the static solution.
F_harm = 100.0
harmonic3 = catory.solve_truss_harmonic_3d(
    nodes3, modal_members3, fixed_dofs=fixed3,
    frequencies_Hz=[0.0, mode1.frequency_Hz],
    nodal_forces={(3, "z"): -F_harm},
    structural_damping=0.02)
static_harm = catory.solve_truss_3d(
    nodes3, static_members3, fixed_dofs=fixed3,
    nodal_forces={(3, "z"): -F_harm})
frf_static = harmonic3.steps[0].displacements_real[3][2]
frf_error = abs(frf_static - static_harm.displacements[3][2])

print("3D symmetric tripod")
print(
    f"Static apex displacement: {w:.6e} m "
    f"(exact {exact_w:.6e} m, rel error {abs(w / exact_w - 1.0):.3e}); "
    f"leg axial force {result3.element_forces[0].axial_force_N:.6f} N "
    f"(exact {exact_axial:.6f} N)")
print(
    f"First modal frequency: {mode1.frequency_Hz:.6f} Hz "
    f"(consistent-mass analytic {f_exact:.6f} Hz, "
    f"rel error {abs(mode1.frequency_Hz / f_exact - 1.0):.3e})")
print(
    f"First buckling load factor: {factor:.6e} N "
    f"(analytic {factor_exact:.6e} N, "
    f"rel error {abs(factor / factor_exact - 1.0):.3e})")
print(
    f"Free-vibration energy drift (100 Newmark steps): {energy_drift:.3e}")
print(
    f"FRF static limit apex displacement: {frf_static:.6e} m "
    f"(static solver {static_harm.displacements[3][2]:.6e} m, "
    f"abs error {frf_error:.3e} m)")

import sys

if len(sys.argv) > 1:
    from pathlib import Path
    import xml.etree.ElementTree as ET

    vtk = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1",
                     byte_order="LittleEndian")
    grid = ET.SubElement(vtk, "UnstructuredGrid")
    piece = ET.SubElement(grid, "Piece", NumberOfPoints=str(len(nodes3)),
                          NumberOfCells=str(len(static_members3)))
    pts = ET.SubElement(piece, "Points")
    ET.SubElement(pts, "DataArray", type="Float64", NumberOfComponents="3",
                  format="ascii").text = " ".join(
        f"{x!r} {y!r} {z!r}" for x, y, z in nodes3)
    cells_el = ET.SubElement(piece, "Cells")
    ET.SubElement(cells_el, "DataArray", type="Int32", Name="connectivity",
                  format="ascii").text = " ".join(
        f"{m.node_i} {m.node_j}" for m in static_members3)
    ET.SubElement(cells_el, "DataArray", type="Int32", Name="offsets",
                  format="ascii").text = " ".join(
        str(2 * (i + 1)) for i in range(len(static_members3)))
    ET.SubElement(cells_el, "DataArray", type="UInt8", Name="types",
                  format="ascii").text = " ".join(
        "3" for _ in static_members3)
    pdata = ET.SubElement(piece, "PointData")
    ET.SubElement(pdata, "DataArray", type="Float64", Name="displacement_m",
                  NumberOfComponents="3", format="ascii").text = " ".join(
        f"{u[0]!r} {u[1]!r} {u[2]!r}" for u in result3.displacements)
    cdata = ET.SubElement(piece, "CellData")
    ET.SubElement(cdata, "DataArray", type="Float64", Name="axial_force_N",
                  format="ascii").text = " ".join(
        f"{ef.axial_force_N!r}" for ef in result3.element_forces)
    ET.SubElement(cdata, "DataArray", type="Float64", Name="stress_Pa",
                  format="ascii").text = " ".join(
        f"{ef.axial_stress_Pa!r}" for ef in result3.element_forces)
    ET.ElementTree(vtk).write(
        Path(sys.argv[1]), encoding="utf-8", xml_declaration=True)
