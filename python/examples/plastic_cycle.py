"""Uniaxial strain cycle of a hardening elastoplastic point material.

    python3 plastic_cycle.py [OUTPUT.vtu]

Material: E = 210 GPa, initial yield 250 MPa, hardening modulus 2 GPa.
The optional VTU file stores the final point state for ParaView.
"""

import sys

import catory

material = catory.PlasticMaterial(
    young_pa=210e9, initial_yield_pa=250e6, hardening_pa=2e9)
strains = [0.001, 0.002, 0.003, 0.001, -0.002, 0.0]
history = material.history(strains)

print("step  eps_total  stress_Pa    eps_p      alpha      dissipation_J_m3  regime")
for step in history:
    print(f"{step.number:>4} {step.total_strain:>10.4e} {step.stress_pa:>12.4e} "
          f"{step.plastic_strain:>10.4e} {step.accumulated_plastic_strain:>10.4e} "
          f"{step.cumulative_dissipation_j_m3:>16.6e}  {step.regime}")
print(f"final stored energy {history.final_step.stored_energy_j_m3:.6e} J/m3, "
      f"cumulative dissipation {history.final_state.cumulative_dissipation_j_m3:.6e} J/m3")


def write_vtu(path, final):
    values = [
        ("stress_Pa", final.stress_pa),
        ("accumulated_plastic_strain", final.accumulated_plastic_strain),
        ("stored_energy_J_m3", final.stored_energy_j_m3),
        ("cumulative_dissipation_J_m3", final.cumulative_dissipation_j_m3),
    ]
    arrays = "\n        ".join(
        f'<DataArray type="Float64" Name="{name}" format="ascii">{value!r}</DataArray>'
        for name, value in values)
    text = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="1" NumberOfCells="1">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">0 0 0</DataArray>
      </Points>
      <PointData>
        {arrays}
      </PointData>
      <CellData/>
      <Cells>
        <DataArray type="Int32" Name="connectivity" format="ascii">0</DataArray>
        <DataArray type="Int32" Name="offsets" format="ascii">1</DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">1</DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"""
    with open(path, "w", encoding="utf-8") as output:
        output.write(text)


if len(sys.argv) > 1:
    write_vtu(sys.argv[1], history.final_step)
