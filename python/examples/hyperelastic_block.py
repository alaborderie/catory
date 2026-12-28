"""Load cycle of a 3D neo-Hookean block in one solver run.

    python3 hyperelastic_block.py [CURVE.json] [FINAL.vtu]

Builds a 1 m x 0.5 m x 0.5 m block of T4 elements: E = 1000 Pa, nu = 0.3.
The left face is held in x, the right face is driven to ux = 0.2 m
(uniaxial stretch) and the lateral faces at y = 0 and z = 0 are symmetry planes.
A single `SolidModel.solve()` follows fractions 0.5, 1.0, 0.5, 0.0 and 1.0:
loading, peak, unloading, return to the stress-free reference state and
reloading to the peak. The optional JSON file stores the per-fraction curve
(reaction resultants, stored energy, extrema of J, Newton iterations and
accepted residual) and the VTU file stores the final loaded state with Cauchy
stresses and displacements for ParaView. With one argument ending in `.vtu`
the JSON is written to hyperelastic_block.json; with one `.json` argument the
VTU is written beside it; no arguments use both default names.
"""

import json
import sys
from pathlib import Path

import catory

YOUNG = 1000.0
POISSON = 0.3
LENGTH = 1.0
WIDTH = 0.5
HEIGHT = 0.5
PEAK_DISPLACEMENT = 0.2
FRACTIONS = (0.5, 1.0, 0.5, 0.0, 1.0)


def make_model():
    mesh = catory.box(LENGTH, WIDTH, HEIGHT, 2, 2, 2)
    model = catory.SolidModel(
        mesh, YOUNG, POISSON, fractions=FRACTIONS, hyperelastic=True)
    model.fix("xmin", ux=0.0)
    model.fix("xmax", ux=PEAK_DISPLACEMENT)
    model.fix("ymin", uy=0.0)
    model.fix("zmin", uz=0.0)
    return model, mesh


def fraction_curve(result):
    if len(result.fraction_history) != len(FRACTIONS):
        raise RuntimeError("expected one diagnostic record per fraction")
    history = []
    for record in result.fraction_history:
        history.append({
            "fraction": record.fraction,
            "prescribed_ux_m": PEAK_DISPLACEMENT * record.fraction,
            "sum_rx_N": record.sum_rx_N,
            "sum_ry_N": record.sum_ry_N,
            "sum_rz_N": record.sum_rz_N,
            "energy_J": record.energy_J,
            "min_J": record.min_J,
            "max_J": record.max_J,
            "iterations": record.newton_iterations,
            "residual": record.accepted_residual_norm,
        })
    return history


def _paths(arguments):
    if len(arguments) == 0:
        return Path("hyperelastic_block.json"), Path("hyperelastic_block.vtu")
    if len(arguments) == 1:
        first = Path(arguments[0])
        if first.suffix.lower() == ".json":
            return first, first.with_suffix(".vtu")
        return Path("hyperelastic_block.json"), first
    if len(arguments) == 2:
        return Path(arguments[0]), Path(arguments[1])
    raise SystemExit("usage: hyperelastic_block.py [CURVE.json] [FINAL.vtu]")


def main(arguments):
    json_path, vtu_path = _paths(arguments)
    model, mesh = make_model()
    result = model.solve()
    history = fraction_curve(result)
    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    result.write_vtu(vtu_path)
    print("fraction prescribed_ux_m sum_rx_N sum_ry_N sum_rz_N energy_J "
          "min_J max_J iterations")
    for row in history:
        print(f"{row['fraction']:.1f} {row['prescribed_ux_m']:.6e} "
              f"{row['sum_rx_N']:.6e} {row['sum_ry_N']:.6e} "
              f"{row['sum_rz_N']:.6e} {row['energy_J']:.6e} "
              f"{row['min_J']:.6e} {row['max_J']:.6e} "
              f"{row['iterations']}")
    max_ux = max(u[0] for u in result.displacement)
    print(f"final sxx_Pa {result.stress[0][0]:.6e} max_ux_m {max_ux:.6e}")


if __name__ == "__main__":
    main(sys.argv[1:])
