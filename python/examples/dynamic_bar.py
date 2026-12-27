"""Two-section linear elastic bar under a sinusoidal right-end force.

    python3 dynamic_bar.py [OUTPUT.vtu]

The geometry and elastic moduli come from a two-element `PlasticChain`
reference; the densities are supplied explicitly through
`DynamicBar.from_plastic_chain`. The yield stresses and hardening moduli of
the plastic materials are not transferred: `dynamics` is linear elastic only
and carries no plastic state or plastic history.

The optional VTU file stores the final nodal displacement, velocity and
acceleration plus the element strains and stresses.
"""

import math
import sys

import catory

DT_S = 5.0e-5
STEPS = 41
PLASTIC_REFERENCE = catory.PlasticChain([
    catory.ChainElement(1.0, 1.0e-4, catory.PlasticMaterial(210e9, 250e6, 2e9)),
    catory.ChainElement(1.2, 2.0e-4, catory.PlasticMaterial(70e9, 120e6, 0.0)),
])
DENSITIES_KG_M3 = [7800.0, 2700.0]
FORCES_N = [
    500.0 * math.sin(2.0 * math.pi * index / 20.0)
    for index in range(STEPS)
]


def write_vtu(path, step):
    points = "\n".join(
        f"{node.x_m!r} 0.0 0.0" for node in step.nodes)
    point_fields = [
        ("displacement_m", [node.displacement_m for node in step.nodes]),
        ("velocity_m_s", [node.velocity_m_s for node in step.nodes]),
        ("acceleration_m_s2", [node.acceleration_m_s2 for node in step.nodes]),
    ]
    point_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" NumberOfComponents="3" '
        f'format="ascii">\n'
        + "\n".join(f"{value!r} 0.0 0.0" for value in values)
        + "</DataArray>"
        for name, values in point_fields)
    cell_fields = [
        ("strain", [element.strain for element in step.elements]),
        ("stress_Pa", [element.stress_pa for element in step.elements]),
    ]
    cell_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" format="ascii">\n'
        + "\n".join(repr(value) for value in values)
        + "</DataArray>"
        for name, values in cell_fields)
    connectivity = " ".join(
        f"{index} {index + 1}" for index in range(len(step.elements)))
    offsets = " ".join(
        str(2 * (index + 1)) for index in range(len(step.elements)))
    types = " ".join("3" for _ in step.elements)
    text = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="{len(step.nodes)}" NumberOfCells="{len(step.elements)}">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
{points}
        </DataArray>
      </Points>
      <PointData>
        {point_data}
      </PointData>
      <CellData>
        {cell_data}
      </CellData>
      <Cells>
        <DataArray type="Int64" Name="connectivity" format="ascii">{connectivity}</DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">{offsets}</DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">{types}</DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"""
    with open(path, "w", encoding="utf-8") as output:
        output.write(text)


bar = catory.DynamicBar.from_plastic_chain(PLASTIC_REFERENCE, DENSITIES_KG_M3)
history = bar.history(FORCES_N, DT_S)
print("step   time_ms   force_N   u_right_um   reaction_N   kinetic_J   elastic_J   work_J")
for step in history:
    print(f"{step.number:>4} {step.time_s * 1e3:>9.4f} {step.force_right_n:>9.2f} "
          f"{step.nodes[-1].displacement_m * 1e6:>12.5f} "
          f"{step.reaction_left_n:>12.4f} {step.kinetic_energy_j:>10.6f} "
          f"{step.elastic_energy_j:>10.6f} {step.external_work_j:>10.6f}")
final = history.final_step
initial_energy = (history.initial_step.kinetic_energy_j
                  + history.initial_step.elastic_energy_j)
balance_error = final.external_work_j - (
    final.kinetic_energy_j + final.elastic_energy_j - initial_energy)
print(f"final work-energy balance error: {balance_error:.3e} J")

if len(sys.argv) > 1:
    write_vtu(sys.argv[1], final)
