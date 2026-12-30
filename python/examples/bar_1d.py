"""Steel 1D bar in axial tension via `catory.bar` (SI units).

Matches `./examples/steel.sh`: L = 2 m, A = 1e-4 m^2, E = 210 GPa, F = 1000 N, n = 4.
Exact tip displacement: u(L) = F L / (E A) = 2 / 21000 m ~= 9.523809523809524e-5 m.

    PYTHONPATH=python python3 python/examples/bar_1d.py [OUTPUT.vtu]
"""

import sys

from catory.bar import Bar1D, BarResult


def write_vtu(path: str, result: BarResult) -> None:
    """Write a 1D VTK_LINE UnstructuredGrid (.vtu) with nodal and element fields."""
    points = "\n".join(f"{node.x_m!r} 0.0 0.0" for node in result.nodes)
    displacement = "\n".join(f"{node.u_m!r} 0.0 0.0" for node in result.nodes)
    reaction = "\n".join(repr(node.reaction_n) for node in result.nodes)
    forces = result.element_forces_n
    stresses = [force / result.area_m2 for force in forces]
    strains = [
        (result.nodes[e + 1].u_m - result.nodes[e].u_m)
        / (result.nodes[e + 1].x_m - result.nodes[e].x_m)
        for e in range(result.elements)
    ]
    cell_fields = [
        ("axial_force_N", forces),
        ("stress_Pa", stresses),
        ("strain", strains),
    ]
    cell_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" format="ascii">\n'
        + "\n".join(repr(value) for value in values)
        + "</DataArray>"
        for name, values in cell_fields
    )
    connectivity = " ".join(f"{e} {e + 1}" for e in range(result.elements))
    offsets = " ".join(str(2 * (e + 1)) for e in range(result.elements))
    types = " ".join("3" for _ in range(result.elements))
    text = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="{len(result.nodes)}" NumberOfCells="{result.elements}">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
{points}
        </DataArray>
      </Points>
      <PointData>
        <DataArray type="Float64" Name="displacement_m" NumberOfComponents="3" format="ascii">
{displacement}
        </DataArray>
        <DataArray type="Float64" Name="reaction_N" format="ascii">
{reaction}
        </DataArray>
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


def main() -> None:
    model = Bar1D(
        length_m=2.0,
        area_m2=1e-4,
        young_pa=210e9,
        force_n=1000.0,
        elements=4,
    )
    result = model.solve()
    exact_tip = model.force_n * model.length_m / (model.young_pa * model.area_m2)
    print(f"nodes: {len(result.nodes)} ({result.elements} elements)")
    for node in result.nodes:
        print(
            f"  node {node.index}: x={node.x_m:.6g} m, "
            f"u={node.u_m:.12e} m, reaction={node.reaction_n:.6g} N"
        )
    print(f"tip displacement: {result.tip_displacement_m:.15e} m (exact {exact_tip:.15e} m)")
    print(f"support reaction: {result.support_reaction_n:.6g} N")
    print(f"equilibrium error: {result.equilibrium_error_n:.3e} N")
    if len(sys.argv) > 1:
        write_vtu(sys.argv[1], result)


if __name__ == "__main__":
    main()
