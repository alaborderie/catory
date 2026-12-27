"""Two-section elastic bar with a rigid unilateral stop under nodal loads.

    python3 contact_bar.py [OUTPUT.vtu]

The geometry and elastic moduli come from a two-element `PlasticChain`
reference through `ContactBar.from_plastic_chain`; yield stresses and
hardening moduli are not transferred because `contact` is linear elastic and
frictionless. The bar has L=0.5 m, A=200 mm^2, E=70 GPa on the left and
L=1.2 m, A=100 mm^2, E=210 GPa on the right, with a rigid stop at node 1 at
gap 0.1 mm. Nodal loads at nodes 1 and 2 close the stop and then release it.

The optional VTU file stores the final nodal displacement and contact force
plus the element strain, stress, force and stored energy.
"""

import sys

import catory

PLASTIC_REFERENCE = catory.PlasticChain([
    catory.ChainElement(0.5, 2.0e-4, catory.PlasticMaterial(70e9, 120e6, 0.0)),
    catory.ChainElement(1.2, 1.0e-4, catory.PlasticMaterial(210e9, 250e6, 2e9)),
])
STOP_GAP_M = 1.0e-4
LOAD_STEPS_N = [
    {1: 1000.0, 2: 500.0},      # total 1500 N: open
    {1: 1500.0, 2: 2000.0},     # total 3500 N: contact at node 1
    {1: 500.0, 2: 1000.0},      # total 1500 N: release and reopen
    {1: -500.0, 2: 100.0},      # compression: open
]


def write_vtu(path, step):
    contact_by_node = [0.0] * len(step.nodes)
    for stop in step.stops:
        contact_by_node[stop.node] = stop.contact_force_n
    point_fields = [
        ("displacement_m", 3, [
            value for node in step.nodes
            for value in (node.displacement_m, 0.0, 0.0)]),
        ("contact_force_N", 1, contact_by_node),
    ]
    cell_fields = [
        ("strain", [element.strain for element in step.elements]),
        ("stress_Pa", [element.stress_pa for element in step.elements]),
        ("force_N", [element.force_n for element in step.elements]),
        ("stored_energy_J", [element.stored_energy_j for element in step.elements]),
    ]
    write_line_grid(path, step, point_fields, cell_fields)


def write_line_grid(path, step, point_fields, cell_fields):
    points = "\n".join(f"{node.x_m!r} 0.0 0.0" for node in step.nodes)
    point_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" '
        f'NumberOfComponents="{components}" format="ascii">\n'
        + "\n".join(repr(value) for value in values)
        + "</DataArray>"
        for name, components, values in point_fields)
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


if __name__ == "__main__":
    bar = catory.ContactBar.from_plastic_chain(
        PLASTIC_REFERENCE, [(1, STOP_GAP_M)])
    history = bar.history(LOAD_STEPS_N)
    print("step active u1_um u2_um lambda_N reaction_N residual_J")
    for step in history:
        print(f"{step.number:>4} {step.active_stops:>6} "
              f"{step.nodes[1].displacement_m * 1e6:>8.4f} "
              f"{step.nodes[2].displacement_m * 1e6:>8.4f} "
              f"{step.contact_forces_n[0]:>9.3f} "
              f"{step.reaction_left_n:>11.3f} {step.energy_residual_j:>10.3e}")
    final = history.final_step
    print(f"final stored energy: {final.stored_energy_j:.9f} J")
    print(f"final contact status: {final.stop_statuses[0]}")

    if len(sys.argv) > 1:
        write_vtu(sys.argv[1], final)
