"""Coupled 2D T3 reinforced-concrete tie with Mazars tension damage and rebar.

    python3 reinforced_tie.py [OUTPUT.vtu]

Runs the installed `catory.reinforced` interface on the canonical 0.8 m x 0.15 m
rectangular concrete tie (thickness 0.1 m, `local_net_volume`) reinforced by a
central straight elastoplastic steel bar (`As = 3e-4 m^2`), through tensile
damage, steel yielding, unloading and reloading.  Also runs the 1D uniaxial tie
entrypoint on the same constitutive parameters for comparison.

The optional VTU file stores the final coupled 2D T3 mesh state: node
coordinates, nodal displacements and total internal forces in PointData, element
strains, stresses, Mazars damage/kappa and stored energy in CellData, and global
reaction/energy scalars in FieldData.
"""
from __future__ import annotations

import sys

import catory.reinforced as reinforced

EC_PA = 30.0e9
NU = 0.0
K0 = 1.0e-4
AT = 0.8
BT = 10000.0
ES_PA = 210.0e9
FY_PA = 500.0e6
H_PA = 2.0e9
AS_M2 = 3.0e-4
THICKNESS_M = 0.1
LENGTH_M = 0.8
HEIGHT_M = 0.15
LOADS_M = (0.0, 4.0e-5, 2.0e-4, 8.0e-4, 2.4e-3, 3.2e-3, 8.0e-4, 0.0)


def structured_mesh(nx: int, ny: int, width: float, height: float):
    nodes = [
        (width * i / nx, height * j / ny)
        for j in range(ny + 1)
        for i in range(nx + 1)
    ]
    triangles = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            n1 = n0 + 1
            n2 = n0 + (nx + 1)
            n3 = n2 + 1
            triangles.extend(((n0, n1, n3), (n0, n3, n2)))
    return nodes, triangles


def build_coupled_tie():
    nodes, triangles = structured_mesh(4, 3, LENGTH_M, HEIGHT_M)
    rebar = reinforced.Rebar(AS_M2, 0.0, 0.5 * HEIGHT_M, LENGTH_M, 0.5 * HEIGHT_M)
    fixed = ((0, 0), (5, 0), (10, 0), (15, 0), (0, 1))
    driven = ((4, 0), (9, 0), (14, 0), (19, 0))
    return reinforced.CoupledTieModel(
        reinforced.MazarsConcrete(EC_PA, NU, K0, AT, BT),
        reinforced.Steel(ES_PA, FY_PA, H_PA),
        THICKNESS_M,
        "local_net_volume",
        nodes,
        triangles,
        rebar,
        fixed,
        driven,
    )


def write_vtu(path: str, model: reinforced.CoupledTieModel, step: reinforced.CoupledStepRecord) -> None:
    points = "\n".join(f"{x!r} {y!r} 0.0" for x, y in model.nodes)
    displacements = "\n".join(
        f"{node.ux!r} {node.uy!r} 0.0" for node in step.nodes
    )
    forces = "\n".join(
        f"{node.fx_total!r} {node.fy_total!r} 0.0" for node in step.nodes
    )
    cell_fields = [
        ("exx", [el.exx for el in step.concrete_elements]),
        ("sxx_Pa", [el.sxx for el in step.concrete_elements]),
        ("damage", [el.damage for el in step.concrete_elements]),
        ("kappa", [el.kappa for el in step.concrete_elements]),
        ("stored_energy_J", [el.stored_energy for el in step.concrete_elements]),
    ]
    cell_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" format="ascii">\n'
        + "\n".join(repr(value) for value in values)
        + "\n        </DataArray>"
        for name, values in cell_fields
    )
    global_fields = [
        ("u_bar_m", step.u_bar),
        ("reaction_driven_x_N", step.reaction_driven_x),
        ("tangent_condensed_N_per_m", step.tangent_condensed),
        ("residual_max_N", step.residual_max),
        ("energy_total_J", step.energy_total),
        ("diss_total_cum_J", step.diss_total_cum),
    ]
    field_data = "\n".join(
        f'<DataArray type="Float64" Name="{name}" NumberOfTuples="1" format="ascii">'
        f"{value!r}</DataArray>"
        for name, value in global_fields
    )
    connectivity = " ".join(
        f"{a} {b} {c}" for a, b, c in model.triangles
    )
    offsets = " ".join(str(3 * (i + 1)) for i in range(len(model.triangles)))
    types = " ".join("5" for _ in model.triangles)
    text = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <FieldData>
      {field_data}
    </FieldData>
    <Piece NumberOfPoints="{len(model.nodes)}" NumberOfCells="{len(model.triangles)}">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
{points}
        </DataArray>
      </Points>
      <PointData>
        <DataArray type="Float64" Name="displacement_m" NumberOfComponents="3" format="ascii">
{displacements}
        </DataArray>
        <DataArray type="Float64" Name="total_force_N" NumberOfComponents="3" format="ascii">
{forces}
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


def main(argv: list[str]) -> int:
    if len(argv) > 2:
        sys.stderr.write("usage: reinforced_tie.py [OUTPUT.vtu]\n")
        return 2

    model = build_coupled_tie()
    coupled = reinforced.solve_coupled_tie(model, LOADS_M)
    print("step   u_bar_mm   reaction_kN   damage   steel_regime   tangent_MN_m   residual_N")
    for step in coupled.steps:
        damage = max(el.damage for el in step.concrete_elements)
        regime = step.steel_segments[0].steel_regime
        print(
            f"{step.step:>4} {step.u_bar * 1e3:>10.4f} "
            f"{step.reaction_driven_x * 1e-3:>13.3f} {damage:>8.5f} "
            f"{regime:>14} {step.tangent_condensed * 1e-6:>14.4f} "
            f"{step.residual_max:>12.3e}"
        )

    ac_net = HEIGHT_M * THICKNESS_M - AS_M2
    tie_1d = reinforced.solve(
        reinforced.Concrete(EC_PA, K0, AT, BT),
        reinforced.Steel(ES_PA, FY_PA, H_PA),
        reinforced.Section(ac_net, AS_M2),
        [u / LENGTH_M for u in LOADS_M],
    )
    print(
        f"\n1D tie final force = {tie_1d.steps[-1].force:.3f} N, "
        f"2D coupled final reaction = {coupled.steps[-1].reaction_driven_x:.3f} N"
    )

    if len(argv) == 2:
        write_vtu(argv[1], model, coupled.steps[-1])
        print(f"wrote VTU: {argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
