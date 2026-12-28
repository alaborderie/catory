"""Load cycle of the 2D plane-stress neo-Hookean strip in one solver run.

    python3 hyperelastic_strip.py [CURVE.json] [FINAL.vtu]

Builds the 1 m x 0.5 m strip of `plane/examples/hyperelastic_strip.txt`:
E = 1000 Pa, nu = 0.3, reference thickness 0.1 m, left edge fixed in x,
bottom-left node fixed in y and the right edge driven to ux = 0.3 m (stretch
1.3). A single `PlaneModel.solve()` follows fractions 0.5, 1.0, 0.5, 0.0 and
1.0: loading, peak, unloading, return to the stress-free reference state and
reloading to the peak. The optional JSON file stores the per-fraction curve
(reaction resultants, stored energy, extrema of J and of the thickness
stretch, Newton iterations and accepted residual) and the VTU file stores the
final loaded state with Cauchy stresses and displacements for ParaView. With
one argument ending in `.vtu` the JSON is written to hyperelastic_strip.json;
with one `.json` argument the VTU is written beside it; no arguments use both
default names.
"""

import json
import sys
from pathlib import Path

import catory

YOUNG = 1000.0
POISSON = 0.3
THICKNESS = 0.1
LENGTH = 1.0
HEIGHT = 0.5
PEAK_DISPLACEMENT = 0.3
FRACTIONS = (0.5, 1.0, 0.5, 0.0, 1.0)


def make_model():
    mesh = catory.rectangle(LENGTH, HEIGHT, 2, 2)
    model = catory.PlaneModel(
        mesh, YOUNG, POISSON, THICKNESS,
        fractions=FRACTIONS, hyperelastic=True)
    model.fix("xmin", ux=0.0)
    bottom_left = min(mesh.nodes("xmin"), key=lambda n: mesh.points[n][1])
    model.fix(bottom_left, uy=0.0)
    model.fix("xmax", ux=PEAK_DISPLACEMENT)
    return model, mesh


def fraction_curve(result):
    if len(result.fraction_history) != len(FRACTIONS):
        raise RuntimeError("expected one diagnostic record per fraction")
    history = []
    for record in result.fraction_history:
        values = (record.energy_J, record.min_J, record.max_J,
                  record.min_thickness, record.max_thickness)
        if any(value is None for value in values):
            raise RuntimeError("hyperelastic fraction diagnostics are incomplete")
        history.append({
            "fraction": record.fraction,
            "prescribed_ux_m": PEAK_DISPLACEMENT * record.fraction,
            "sum_reactions_N": record.sum_rx_N,
            "sum_fy_N": record.sum_fy_N,
            "energy_J": record.energy_J,
            "min_J": record.min_J,
            "max_J": record.max_J,
            "min_thickness": record.min_thickness,
            "max_thickness": record.max_thickness,
            "iterations": record.newton_iterations,
            "residual": record.accepted_residual_norm,
        })
    return history


def _paths(arguments):
    if len(arguments) == 0:
        return Path("hyperelastic_strip.json"), Path("hyperelastic_strip.vtu")
    if len(arguments) == 1:
        first = Path(arguments[0])
        if first.suffix.lower() == ".json":
            return first, first.with_suffix(".vtu")
        return Path("hyperelastic_strip.json"), first
    if len(arguments) == 2:
        return Path(arguments[0]), Path(arguments[1])
    raise SystemExit("usage: hyperelastic_strip.py [CURVE.json] [FINAL.vtu]")


def main(arguments):
    json_path, vtu_path = _paths(arguments)
    model, mesh = make_model()
    result = model.solve()
    history = fraction_curve(result)
    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    result.write_vtu(vtu_path)
    print("fraction prescribed_ux_m sum_reactions_N energy_J min_J min_thickness iterations")
    for row in history:
        print(f"{row['fraction']:.1f} {row['prescribed_ux_m']:.6e} "
              f"{row['sum_reactions_N']:.6e} {row['energy_J']:.6e} "
              f"{row['min_J']:.6e} {row['min_thickness']:.6e} "
              f"{row['iterations']}")
    max_ux = max(u[0] for u in result.displacement)
    print(f"final sxx_Pa {result.stress[0][0]:.6e} max_ux_m {max_ux:.6e}")


if __name__ == "__main__":
    main(sys.argv[1:])
