"""Uniaxial 3D T4 elastoplastic cycles (elastic unloading and reverse yielding).

    python3 plastic_solid_cycle.py [SUMMARY.json] [FINAL.vtu]

Runs the single-tetrahedron uniaxial tension-unloading benchmark in SI units
(m, N, Pa):

- Vertices: (0, 0, 0), (0.10, 0, 0), (0, 0.03, 0), (0, 0, 0.02) m
  (100 mm x 30 mm x 20 mm; effective axial section A = B * C / 6 = 1e-4 m^2).
- Material: E = 200 GPa, nu = 0.3, sy = 250 MPa, H = 2 GPa.
- Supports: every zero coordinate is fixed; vertex 2 is driven along x while
  lateral displacements uy of vertex 3 and uz of vertex 4 stay free.

Two load cycles are compared through observable `solid` outputs (stresses,
nodal reactions, free lateral displacements, and per-fraction Newton
diagnostics) using loading prefixes `(1.0,)` and `(1.0, 0.0)`:

1. Short cycle (peak axial strain 0.002 -> 0): yields in tension to
   sigma_xx = 251.4851485 MPa, then unloads elastically to
   sigma_xx = -148.5148515 MPa (R2_x = -14851.485149 N).
2. Long cycle (peak axial strain 0.004 -> 0): yields in tension to
   sigma_xx = 255.4455446 MPa, then yields in reverse compression at zero
   displacement to sigma_xx = -258.3080090 MPa (R2_x = -25830.800902 N),
   despite non-negative load fractions.

When supported by solid, JSON and VTU include the final accepted plastic_strain
(XX YY ZZ XY YZ XZ, tensor shears) and equivalent_plastic_strain (cumulative p).
The optional JSON file stores the observable results of both cycles and the
VTU file stores the final unloaded state of the long cycle for ParaView. With
one `.vtu` argument the JSON is written to `plastic_solid_cycle.json`; with
one `.json` argument the VTU is written beside it; no arguments use both
default names.
"""

import json
import sys
from pathlib import Path

import catory

YOUNG = 200e9
POISSON = 0.3
YIELD = 250e6
HARDENING = 2e9
LENGTH = 0.10
WIDTH = 0.03
HEIGHT = 0.02
SHORT_PEAK_STRAIN = 0.002
LONG_PEAK_STRAIN = 0.004


def make_tetrahedron_mesh():
    points = [
        (0.0, 0.0, 0.0),
        (LENGTH, 0.0, 0.0),
        (0.0, WIDTH, 0.0),
        (0.0, 0.0, HEIGHT),
    ]
    cells = [(0, 1, 2, 3)]
    return catory.Mesh(points, cells)


def make_model(peak_strain, fractions):
    mesh = make_tetrahedron_mesh()
    model = catory.SolidModel(
        mesh, YOUNG, POISSON,
        fractions=fractions,
        plastic=(YIELD, HARDENING),
    )
    model.fix(0, ux=0.0, uy=0.0, uz=0.0)
    model.fix(1, ux=peak_strain * LENGTH, uy=0.0, uz=0.0)
    model.fix(2, ux=0.0, uz=0.0)
    model.fix(3, ux=0.0, uy=0.0)
    return model, mesh


def _summarize_state(label, peak_strain, fractions, result):
    sxx, syy, szz, sxy, syz, szx = result.stress[0]
    state = {
        "label": label,
        "peak_strain": peak_strain,
        "fractions": list(fractions),
        "sigma_xx_Pa": sxx,
        "sigma_yy_Pa": syy,
        "sigma_zz_Pa": szz,
        "sigma_xy_Pa": sxy,
        "sigma_yz_Pa": syz,
        "sigma_zx_Pa": szx,
        "von_mises_Pa": result.von_mises[0],
        "reaction_node2_x_N": result.reaction[1][0],
        "uy_node3_m": result.displacement[2][1],
        "uz_node4_m": result.displacement[3][2],
        "history": [
            {
                "fraction": record.fraction,
                "newton_iterations": record.newton_iterations,
                "accepted_residual_norm": record.accepted_residual_norm,
            }
            for record in result.fraction_history
        ],
    }
    if result.plastic_strain:
        state["plastic_strain"] = list(result.plastic_strain[0])
        state["equivalent_plastic_strain"] = result.equivalent_plastic_strain[0]
    return state


def _paths(arguments):
    if len(arguments) == 0:
        return Path("plastic_solid_cycle.json"), Path("plastic_solid_cycle.vtu")
    if len(arguments) == 1:
        first = Path(arguments[0])
        if first.suffix.lower() == ".json":
            return first, first.with_suffix(".vtu")
        return Path("plastic_solid_cycle.json"), first
    if len(arguments) == 2:
        return Path(arguments[0]), Path(arguments[1])
    raise SystemExit("usage: plastic_solid_cycle.py [SUMMARY.json] [FINAL.vtu]")


def main(arguments):
    json_path, vtu_path = _paths(arguments)
    runs = (
        ("short_peak", SHORT_PEAK_STRAIN, (1.0,)),
        ("short_unload", SHORT_PEAK_STRAIN, (1.0, 0.0)),
        ("long_peak", LONG_PEAK_STRAIN, (1.0,)),
        ("long_unload", LONG_PEAK_STRAIN, (1.0, 0.0)),
    )
    summary = []
    final_result = None
    for label, peak_strain, fractions in runs:
        model, _ = make_model(peak_strain, fractions)
        result = model.solve()
        summary.append(_summarize_state(label, peak_strain, fractions, result))
        final_result = result

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    final_result.write_vtu(vtu_path)

    print("case sigma_xx_MPa R2_x_N uy3_mm uz4_mm final_iters")
    for row in summary:
        print(
            f"{row['label']} "
            f"{row['sigma_xx_Pa'] / 1e6:.6f} "
            f"{row['reaction_node2_x_N']:.6f} "
            f"{row['uy_node3_m'] * 1e3:.6f} "
            f"{row['uz_node4_m'] * 1e3:.6f} "
            f"{row['history'][-1]['newton_iterations']}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
