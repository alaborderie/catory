"""Force-displacement curve of the 2D elastoplastic strip in one solver run.

    python3 plastic_curve.py [HISTORY.json] [FINAL.vtu]

Builds the 1 m x 1 m plane-stress strip of the uniaxial oracle: E = 100 GPa,
nu = 0, sy = 100 MPa, H = 25 GPa, thickness 1 m. The right edge is driven to
ux = D * v with D = 3.5 mm at fractions v = 0.5, 1.0, 0.4, 0.0 (load, peak,
unload, reverse flow to zero). A single `PlaneModel.solve()` returns the four
per-fraction reaction resultants from the solver diagnostics. The optional
JSON file stores the force-displacement history and the VTU file the final
state with stresses and recovered plastic fields. With one argument ending in
`.vtu` the JSON is written to `plastic_curve.json`; with one `.json` argument
the VTU is written beside it; no arguments use both default names.
"""

import json
import sys
from pathlib import Path

import catory

YOUNG = 100e9
POISSON = 0.0
YIELD = 100e6
HARDENING = 25e9
THICKNESS = 1.0
LENGTH = 1.0
HEIGHT = 1.0
PEAK_DISPLACEMENT = 3.5e-3
FRACTIONS = (0.5, 1.0, 0.4, 0.0)


def make_model():
    mesh = catory.rectangle(LENGTH, HEIGHT, 4, 4)
    model = catory.PlaneModel(
        mesh, YOUNG, POISSON, THICKNESS,
        plastic=(YIELD, HARDENING), fractions=FRACTIONS)
    model.fix("xmin", ux=0.0)
    model.fix(0, uy=0.0)
    model.fix("xmax", ux=PEAK_DISPLACEMENT)
    return model, mesh


def force_displacement(result):
    if len(result.fraction_history) != len(FRACTIONS):
        raise RuntimeError("expected one diagnostic record per fraction")
    history = []
    for record in result.fraction_history:
        history.append({
            "fraction": record.fraction,
            "prescribed_ux_m": PEAK_DISPLACEMENT * record.fraction,
            "sum_reactions_N": record.sum_rx_N,
            "iterations": record.newton_iterations,
            "residual": record.accepted_residual_norm,
        })
    return history


def _paths(arguments):
    if len(arguments) == 0:
        return Path("plastic_curve.json"), Path("plastic_curve.vtu")
    if len(arguments) == 1:
        first = Path(arguments[0])
        if first.suffix.lower() == ".json":
            return first, first.with_suffix(".vtu")
        return Path("plastic_curve.json"), first
    if len(arguments) == 2:
        return Path(arguments[0]), Path(arguments[1])
    raise SystemExit("usage: plastic_curve.py [HISTORY.json] [FINAL.vtu]")


def main(arguments):
    json_path, vtu_path = _paths(arguments)
    model, mesh = make_model()
    result = model.solve()
    history = force_displacement(result)
    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    result.write_vtu(vtu_path)
    print("fraction prescribed_ux_m sum_reactions_N iterations residual")
    for row in history:
        print(f"{row['fraction']:.1f} {row['prescribed_ux_m']:.6e} "
              f"{row['sum_reactions_N']:.6e} {row['iterations']} "
              f"{row['residual']:.3e}")
    top_left = max(mesh.nodes("xmin"), key=lambda n: mesh.points[n][1])
    print(f"final sxx_Pa {result.stress[0][0]:.6e} "
          f"uy_top_m {result.displacement[top_left][1]:.6e}")


if __name__ == "__main__":
    main(sys.argv[1:])
