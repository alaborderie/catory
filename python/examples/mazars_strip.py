"""Tension, unloading, zero-load and reloading cycle of a plane-stress Mazars strip.

    python3 mazars_strip.py [CURVE.json] [FINAL.vtu]

Builds the 1 m x 0.2 m strip of `plane/examples/mazars_strip.txt`:
E = 1000 Pa, nu = 0.3, thickness 0.1 m, Mazars parameters
(K0, AT, BT, AC, BC) = (1e-4, 0.5, 2000, 1.34, 2537), left edge fixed in x,
bottom-left node fixed in y and the right edge driven to ux = 0.0003 m.
A single `PlaneModel.solve()` follows fractions 0.5, 1.0, 0.35, 0.0 and 0.8:
loading, peak, partial unloading, zero load and reloading. The optional JSON
file stores the per-fraction records and their per-element immutable history
(kappa, damage, equivalent strain, weights, branch damages) and the VTU file
stores the final loaded state with stress, damage and kappa cell fields for
ParaView. With one argument ending in `.vtu` the JSON is written to
mazars_strip.json; with one `.json` argument the VTU is written beside it; no
arguments use both default names.
"""

import json
import sys
from pathlib import Path

import catory

YOUNG = 1000.0
POISSON = 0.3
THICKNESS = 0.1
LENGTH = 1.0
HEIGHT = 0.2
PEAK_DISPLACEMENT = 0.0003
MAZARS = (1e-4, 0.5, 2000.0, 1.34, 2537.0)
FRACTIONS = (0.5, 1.0, 0.35, 0.0, 0.8)


def make_model():
    mesh = catory.rectangle(LENGTH, HEIGHT, 2, 2)
    model = catory.PlaneModel(
        mesh, YOUNG, POISSON, THICKNESS,
        mazars=MAZARS, fractions=FRACTIONS)
    model.fix("xmin", ux=0.0)
    model.fix(0, uy=0.0)
    model.fix("xmax", ux=PEAK_DISPLACEMENT)
    return model, mesh


def fraction_curve(result):
    if len(result.fraction_history) != len(FRACTIONS):
        raise RuntimeError("expected one Mazars record per fraction")
    history = []
    for record in result.fraction_history:
        if not isinstance(record, catory.MazarsFractionRecord):
            raise RuntimeError("missing Mazars fraction diagnostics")
        history.append({
            "fraction": record.fraction,
            "step": record.step,
            "iterations": record.iterations,
            "residual": record.accepted_residual_norm,
            "sum_rx_N": record.sum_rx_N,
            "sum_fy_N": record.sum_fy_N,
            "elements": [
                {
                    "element": element.element,
                    "kappa": element.kappa,
                    "damage": element.damage,
                    "eps_eq": element.eps_eq,
                    "alpha_t": element.alpha_t,
                    "alpha_c": element.alpha_c,
                    "d_t": element.d_t,
                    "d_c": element.d_c,
                }
                for element in record.elements
            ],
        })
    return history


def _paths(arguments):
    if len(arguments) == 0:
        return Path("mazars_strip.json"), Path("mazars_strip.vtu")
    if len(arguments) == 1:
        first = Path(arguments[0])
        if first.suffix.lower() == ".json":
            return first, first.with_suffix(".vtu")
        return Path("mazars_strip.json"), first
    if len(arguments) == 2:
        return Path(arguments[0]), Path(arguments[1])
    raise SystemExit("usage: mazars_strip.py [CURVE.json] [FINAL.vtu]")


def main(arguments):
    json_path, vtu_path = _paths(arguments)
    model, _ = make_model()
    result = model.solve()
    history = fraction_curve(result)
    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    result.write_vtu(vtu_path)
    print("fraction step iterations sum_rx_N damage kappa")
    for row in history:
        element = row["elements"][0]
        print(f"{row['fraction']:.2f} {row['step']:>4} {row['iterations']:>3} "
              f"{row['sum_rx_N']:.6e} {element['damage']:.6e} "
              f"{element['kappa']:.6e}")
    final = result.fraction_history[-1]
    print(f"final sxx_Pa {result.stress[0][0]:.6e} "
          f"max_damage {max(element.damage for element in final.elements):.6e} "
          f"max_kappa {max(element.kappa for element in final.elements):.6e}")


if __name__ == "__main__":
    main(sys.argv[1:])
