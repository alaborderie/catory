"""Two-section elastoplastic bar in series, with material substitution.

    python3 plastic_bar.py [OUTPUT.vtu]

Geometry and loading follow the two-section reference: left section
L=0.5 m, A=100 mm^2, E=200 GPa, yield 200 MPa, H=20 GPa; right section
L=1.5 m, A=200 mm^2, E=100 GPa, yield 150 MPa, H=10 GPa. The right end
displacement is prescribed in micrometres. The second solve keeps the same
geometry and history but substitutes the two materials between the sections.
The optional VTU file stores the final state of the reference bar.
"""

import sys

import catory

LEFT_MATERIAL = catory.PlasticMaterial(200e9, 200e6, 20e9)
RIGHT_MATERIAL = catory.PlasticMaterial(100e9, 150e6, 10e9)
DISPLACEMENTS_UM = [0, 2000, 5500, 7700, 4500, 1300, -3100, 500]
DISPLACEMENTS_M = [value * 1e-6 for value in DISPLACEMENTS_UM]


def make_bar(left_material, right_material):
    return catory.PlasticChain([
        catory.ChainElement(0.5, 100e-6, left_material),
        catory.ChainElement(1.5, 200e-6, right_material),
    ])


def print_history(title, history):
    print(f"\n{title}")
    print("step   D_mm   u_mid_mm   force_kN   stored_J   dissipated_J   work_J")
    for step in history:
        print(f"{step.number:>4} {step.displacement_m * 1e3:>7.3f} "
              f"{step.nodes[1].displacement_m * 1e3:>10.5f} "
              f"{step.force_n * 1e-3:>10.3f} {step.stored_energy_j:>10.4f} "
              f"{step.cumulative_dissipation_j:>13.4f} "
              f"{step.trapezoid_work_j:>9.4f}")


bar = make_bar(LEFT_MATERIAL, RIGHT_MATERIAL)
history = bar.history(DISPLACEMENTS_M)
print_history("Reference two-section bar", history)
final = history.final_step
print(f"final stored + dissipated = "
      f"{final.stored_energy_j + final.cumulative_dissipation_j:.6f} J, "
      f"trapezoidal work = {final.trapezoid_work_j:.6f} J")

substituted = make_bar(RIGHT_MATERIAL, LEFT_MATERIAL)
other_history = substituted.history(DISPLACEMENTS_M)
print_history("Same sections with the two materials substituted", other_history)
other_final = other_history.final_step
print(f"substituted final stored + dissipated = "
      f"{other_final.stored_energy_j + other_final.cumulative_dissipation_j:.6f} J, "
      f"trapezoidal work = {other_final.trapezoid_work_j:.6f} J")
print("The substituted coarse path crosses slope changes inside steps, so its "
      "trapezoidal work need not equal stored plus dissipated energy.")


def write_vtu(path, step):
    points = "\n".join(
        f"{node.x_m!r} 0.0 0.0" for node in step.nodes)
    displacement = "\n".join(
        f"{node.displacement_m!r} 0.0 0.0" for node in step.nodes)
    cells = [
        ("strain", [element.strain for element in step.elements]),
        ("stress_Pa", [element.stress_pa for element in step.elements]),
        ("accumulated_plastic_strain", [
            element.accumulated_plastic_strain for element in step.elements]),
        ("stored_energy_J", [element.stored_energy_j for element in step.elements]),
        ("cumulative_dissipation_J", [
            element.cumulative_dissipation_j for element in step.elements]),
        ("force_N", [element.force_n for element in step.elements]),
    ]
    cell_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" format="ascii">\n'
        + "\n".join(repr(value) for value in values)
        + "</DataArray>"
        for name, values in cells)
    connectivity = " ".join(
        f"{index} {index + 1}" for index in range(len(step.elements)))
    offsets = " ".join(str(2 * (index + 1))
                       for index in range(len(step.elements)))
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
        <DataArray type="Float64" Name="displacement_m" NumberOfComponents="3" format="ascii">
{displacement}
        </DataArray>
      </PointData>
      <CellData>
        {cell_data}
      </CellData>
      <Cells>
        <DataArray type="Int64" Name="connectivity" format="ascii">{connectivity}</DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">{offsets}</DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">{' '.join(['3'] * len(step.elements))}</DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"""
    with open(path, "w", encoding="utf-8") as output:
        output.write(text)


if len(sys.argv) > 1:
    write_vtu(sys.argv[1], history.final_step)
