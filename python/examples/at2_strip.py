"""Isotropic AT2 phase-field cycle of a plane-stress T3 strip.

    python3 at2_strip.py [CURVE.json] [FINAL.vtu]

Builds the 1 m x 0.2 m strip of `plane/examples/at2_strip.txt`:
E = 1000 Pa, nu = 0.3, thickness 0.1 m, AT2 parameters
(Gc, length, eta) = (1e-5, 0.1, 1e-4), left edge fixed in x, bottom-left
node fixed in y and the right edge driven to ux = 0.0003 m. A single
`PlaneModel.solve()` follows fractions 0.5, 1.0, 0.35, 0.0 and 0.8:
loading, peak, partial unloading, zero load and reloading. The optional JSON
file stores every accepted fraction with its iteration counts, residuals,
energies, nodal damage/displacement/reaction records and elementary mean
degradation. The VTU file stores the final state with stress and von Mises
cell fields, nodal `damage` and cell `mean_g` for ParaView. With one argument
ending in `.vtu` the JSON is written to at2_strip.json; with one `.json`
argument the VTU is written beside it; no arguments use both default names.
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
AT2 = (1e-5, 0.1, 1e-4)
FRACTIONS = (0.5, 1.0, 0.35, 0.0, 0.8)


def make_model():
    mesh = catory.rectangle(LENGTH, HEIGHT, 2, 2)
    model = catory.PlaneModel(
        mesh, YOUNG, POISSON, THICKNESS,
        at2=AT2, fractions=FRACTIONS)
    model.fix("xmin", ux=0.0)
    model.fix(0, uy=0.0)
    model.fix("xmax", ux=PEAK_DISPLACEMENT)
    return model, mesh


def fraction_history(result):
    if len(result.fraction_history) != len(FRACTIONS):
        raise RuntimeError("expected one AT2 record per fraction")
    history = []
    for record in result.fraction_history:
        if not isinstance(record, catory.At2FractionRecord):
            raise RuntimeError("missing AT2 fraction diagnostics")
        history.append({
            "fraction": record.fraction,
            "step": record.step,
            "alternations": record.alternations,
            "linear_iterations": record.linear_iterations,
            "sweeps": record.sweeps,
            "mechanical_residual": record.mechanical_residual,
            "damage_residual": record.damage_residual,
            "elastic_energy_J": record.elastic_energy_J,
            "fracture_energy_J": record.fracture_energy_J,
            "total_energy_J": record.total_energy_J,
            "nodes": [
                {
                    "node": node.node,
                    "damage": node.damage,
                    "ux_m": node.ux_m,
                    "uy_m": node.uy_m,
                    "rx_N": node.rx_N,
                    "ry_N": node.ry_N,
                }
                for node in record.nodes
            ],
            "elements": [
                {
                    "element": element.element,
                    "mean_g": element.mean_g,
                }
                for element in record.elements
            ],
        })
    return history


def _paths(arguments):
    if len(arguments) == 0:
        return Path("at2_strip.json"), Path("at2_strip.vtu")
    if len(arguments) == 1:
        first = Path(arguments[0])
        if first.suffix.lower() == ".json":
            return first, first.with_suffix(".vtu")
        return Path("at2_strip.json"), first
    if len(arguments) == 2:
        return Path(arguments[0]), Path(arguments[1])
    raise SystemExit("usage: at2_strip.py [CURVE.json] [FINAL.vtu]")


def main(arguments):
    json_path, vtu_path = _paths(arguments)
    model, _ = make_model()
    result = model.solve()
    history = fraction_history(result)
    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    result.write_vtu(vtu_path)
    print("fraction step alternations sweeps elastic_J fracture_J total_J max_damage")
    for row in history:
        max_damage = max(node["damage"] for node in row["nodes"])
        print(f"{row['fraction']:.2f} {row['step']:>4} "
              f"{row['alternations']:>4} {row['sweeps']:>6} "
              f"{row['elastic_energy_J']:.6e} "
              f"{row['fracture_energy_J']:.6e} "
              f"{row['total_energy_J']:.6e} {max_damage:.6e}")
    final = history[-1]
    print(f"final sxx_Pa {result.stress[0][0]:.6e} "
          f"max_damage {max(node['damage'] for node in final['nodes']):.6e} "
          f"max_mean_g {max(element['mean_g'] for element in final['elements']):.6e}")


if __name__ == "__main__":
    main(sys.argv[1:])
