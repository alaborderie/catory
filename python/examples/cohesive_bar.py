"""Heterogeneous elastic bar with one mode-I cohesive interface.

    python3 cohesive_bar.py [OUTPUT.vtu]

The geometry and elastic moduli come from a two-section `PlasticChain`
reference through `CohesiveBar.from_plastic_chain`; yield stresses and
hardening are not transferred. The same bar is also built from a
`FiniteStrainBar` through `CohesiveBar.from_finite_strain_bar` to show that
only the ordered reference lengths, areas and elastic moduli are reused.

The bar has a 0.6 m left section (A = 100 mm^2, E = 200 GPa) and a 0.9 m right
section (A = 200 mm^2, E = 100 GPa). The cohesive interface sits at x = 0.5 m
inside the left element, so the binary splits that element into two elastic
sections and creates two distinct nodes at x = 0.5 m. The prescribed
right-end displacement cycle crosses softening, unloading, compression and
reloading; the historical maximum opening is replayed by `resume` without
losing damage.

The optional VTU file stores the final state: all nodes (including the two
distinct interface nodes at the same coordinate), point displacements and
residuals in m and N, resolved section strains and stresses in Pa, forces in
N, stiffnesses in N/m, energies in J, and the interface fields and units in
FieldData.
"""

import sys

import catory

PLASTIC_REFERENCE = catory.PlasticChain([
    catory.ChainElement(0.6, 1.0e-4, catory.PlasticMaterial(200e9, 250e6, 20e9)),
    catory.ChainElement(0.9, 2.0e-4, catory.PlasticMaterial(100e9, 150e6, 10e9)),
])
INTERFACE = catory.CohesiveInterface(
    position_m=0.5,
    area_m2=1.0e-4,
    stiffness_pa_per_m=1.0e13,
    strength_pa=30.0e6,
    fracture_energy_j_m2=10000.0,
)
DISPLACEMENTS_M = [value * 1.0e-6 for value in (0, 100, 300, 200, -50, 200, 400, 100)]


def write_vtu(path, bar, step):
    points = "\n".join(f"{node.x_m!r} 0.0 0.0" for node in step.nodes)
    displacement = "\n".join(
        f"{node.displacement_m!r} 0.0 0.0" for node in step.nodes)
    residuals = "\n".join(repr(node.residual_n) for node in step.nodes)
    point_data = f"""<DataArray type="Float64" Name="displacement_m" NumberOfComponents="3" format="ascii">
{displacement}
        </DataArray>
        <DataArray type="Float64" Name="residual_N" format="ascii">
{residuals}
        </DataArray>"""
    cell_fields = [
        ("strain", [section.strain for section in step.sections]),
        ("stress_Pa", [section.stress_pa for section in step.sections]),
        ("force_N", [section.force_n for section in step.sections]),
        ("stiffness_N_m", [section.stiffness_n_m for section in step.sections]),
        ("stored_energy_J", [section.stored_energy_j for section in step.sections]),
    ]
    cell_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" format="ascii">\n'
        + "\n".join(repr(value) for value in values)
        + "\n        </DataArray>"
        for name, values in cell_fields)
    interface = step.interface
    interface_fields = [
        ("interface_x_m", interface.x_m),
        ("interface_opening_m", interface.opening_m),
        ("interface_max_opening_m", interface.max_opening_m),
        ("interface_traction_Pa", interface.traction_pa),
        ("interface_force_N", interface.force_n),
        ("interface_damage", interface.damage),
        ("interface_secant_stiffness_N_m", interface.secant_stiffness_n_m),
        ("interface_tangent_N_m", interface.tangent_stiffness_n_m),
        ("interface_stored_energy_J", interface.stored_energy_j),
        ("interface_step_dissipation_J", interface.step_dissipation_j),
        ("interface_cumulative_dissipation_J", interface.cumulative_dissipation_j),
    ]
    field_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" NumberOfTuples="1" format="ascii">'
        f"{value!r}</DataArray>"
        for name, value in interface_fields)
    interface_node = bar.interface_node_index
    connectivities = []
    for index in range(len(step.sections)):
        left = index if index < interface_node else index + 1
        connectivities.append(f"{left} {left + 1}")
    connectivity = " ".join(connectivities)
    offsets = " ".join(str(2 * (i + 1)) for i in range(len(step.sections)))
    types = " ".join("3" for _ in step.sections)
    text = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <FieldData>
      {field_data}
    </FieldData>
    <Piece NumberOfPoints="{len(step.nodes)}" NumberOfCells="{len(step.sections)}">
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


def main(argv):
    if len(argv) > 2:
        sys.stderr.write("usage: cohesive_bar.py [OUTPUT.vtu]\n")
        return 2
    bar = catory.CohesiveBar.from_plastic_chain(PLASTIC_REFERENCE, INTERFACE)
    finite_bar = catory.CohesiveBar.from_finite_strain_bar(
        catory.FiniteStrainBar.from_plastic_chain(PLASTIC_REFERENCE), INTERFACE)
    if bar != finite_bar:
        raise SystemExit("geometry and modulus reuse differ")
    if bar != catory.CohesiveBar.from_finite_strain(
            catory.FiniteStrainBar.from_plastic_chain(PLASTIC_REFERENCE),
            INTERFACE):
        raise SystemExit("finite_strain alias differs")

    history = bar.history(DISPLACEMENTS_M)
    print("step   D_mm   force_N   reaction_N  opening_um   damage   stored_J  "
          "dissipated_J   work_J  regime")
    for step in history:
        print(f"{step.number:>4} {step.displacement_m * 1e3:>7.3f} "
              f"{step.force_n:>9.3f} {step.reaction_left_n:>12.3f} "
              f"{step.opening_m * 1e6:>10.4f} {step.damage:>8.5f} "
              f"{step.stored_energy_j:>9.5f} {step.cumulative_dissipation_j:>13.5f} "
              f"{step.exact_work_j:>8.5f}  {step.regime}")

    partial = bar.history(DISPLACEMENTS_M[:3])
    resumed = partial.resume(DISPLACEMENTS_M[3:])
    if resumed.steps != history.steps:
        raise SystemExit("resume replay differs from the full history")
    final = history.final_step
    k = bar.interface_node_index
    print(f"\ninterface x = {final.nodes[k].x_m} m: node {k} u = "
          f"{final.nodes[k].displacement_m} m, node {k + 1} u = "
          f"{final.nodes[k + 1].displacement_m} m, "
          f"opening = {final.interface.opening_m} m")
    print(f"max historical opening = {final.interface.max_opening_m} m, "
          f"damage = {final.interface.damage}, "
          f"cumulative dissipation = {final.interface.cumulative_dissipation_j} J")
    print(f"resumed history replayed {len(resumed)} steps with the same final state: "
          f"reuse from PlasticChain and FiniteStrainBar starts stress-free.")

    if len(argv) == 2:
        write_vtu(argv[1], bar, final)
        print(f"wrote VTU: {argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
