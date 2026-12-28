"""Load, unloading and reversal cycle of a T3 node on a frictional plane.

    python3 friction_cycle.py [CURVE.json] [FINAL.vtu]

Builds a triangle with nodes
(0, 0), (0, 1), (1, 1), top nodes clamped, E = 1000 Pa, nu = 0, thickness
1 m, bottom node carrying (200, -400) N scaled by each fraction and a
frictional contact with gap 0.2 m and mu = 0.25. A single
`PlaneModel.solve()` follows fractions 1/8, 1/4, 1/2, 1, 3/4, 1/2, 3/8 and 0:
opening, closure and positive sliding, unloading with sticking, reversal to
negative slip, and final opening. The optional JSON file stores the per-step
diagnostics (fraction, step, contact and support reaction resultants, counts,
dissipation, maximum penetration and slip, and per-node N, T, clearance,
signed slip and dissipation) and the VTU file stores the final displacement,
reaction and stress fields for ParaView. With one argument ending in `.vtu`
the JSON is written to friction_cycle.json; with one `.json` argument the VTU
is written beside it; no arguments use both default names.
"""

import json
import sys
from pathlib import Path

import catory

YOUNG = 1000.0
POISSON = 0.0
THICKNESS = 1.0
GAP_M = 0.2
MU = 0.25
FORCE_X_N = 200.0
FORCE_Y_N = -400.0
FRACTIONS = (0.125, 0.25, 0.5, 1.0, 0.75, 0.5, 0.375, 0.0)


def make_model():
    mesh = catory.Mesh(
        [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
        [(0, 2, 1)])
    model = catory.PlaneModel(
        mesh, YOUNG, POISSON, THICKNESS, fractions=FRACTIONS)
    model.clamp(1)
    model.clamp(2)
    model.friction(0, gap_m=GAP_M, mu=MU)
    model.force(0, fx=FORCE_X_N, fy=FORCE_Y_N)
    return model, mesh


def fraction_curve(result):
    if len(result.fraction_history) != len(FRACTIONS):
        raise RuntimeError("expected one diagnostic record per fraction")
    history = []
    for record in result.fraction_history:
        if len(record.nodes) != 1:
            raise RuntimeError("expected one contact node per step")
        node = record.nodes[0]
        history.append({
            "fraction": record.fraction,
            "step": record.step,
            "iterations": record.active_set_iterations,
            "residual": record.accepted_residual_norm,
            "sum_rx_N": record.sum_rx_N,
            "sum_fy_N": record.sum_fy_N,
            "active": record.active,
            "open": record.open,
            "stick": record.stick,
            "slip_count": record.slip,
            "dissipation_J": record.dissipation_J,
            "cumulative_dissipation_J": record.cumulative_dissipation_J,
            "max_penetration_M": record.max_penetration_M,
            "max_slip_M": record.max_slip_M,
            "nodes": [
                {
                    "node": node.node,
                    "status": node.status,
                    "normal_N": node.normal_N,
                    "tangential_N": node.tangential_N,
                    "clearance_M": node.clearance_M,
                    "slip_M": node.slip_M,
                    "dissipation_J": node.dissipation_J,
                }
            ],
        })
    return history


def _paths(arguments):
    if len(arguments) == 0:
        return Path("friction_cycle.json"), Path("friction_cycle.vtu")
    if len(arguments) == 1:
        first = Path(arguments[0])
        if first.suffix.lower() == ".json":
            return first, first.with_suffix(".vtu")
        return Path("friction_cycle.json"), first
    if len(arguments) == 2:
        return Path(arguments[0]), Path(arguments[1])
    raise SystemExit("usage: friction_cycle.py [CURVE.json] [FINAL.vtu]")


def main(arguments):
    json_path, vtu_path = _paths(arguments)
    model, mesh = make_model()
    result = model.solve()
    history = fraction_curve(result)
    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    result.write_vtu(vtu_path)
    print("fraction step status normal_N tangential_N clearance_M "
          "cumulative_dissipation_J")
    for row in history:
        node = row["nodes"][0]
        print(f"{row['fraction']:.3f} {row['step']:>4} {node['status']:>8} "
              f"{node['normal_N']:.6e} {node['tangential_N']:.6e} "
              f"{node['clearance_M']:.6e} "
              f"{row['cumulative_dissipation_J']:.6e}")
    final_node = result.fraction_history[-1].nodes[0]
    print(f"final contact_node {final_node.node} status {final_node.status} "
          f"cumulative_dissipation_J "
          f"{result.fraction_history[-1].cumulative_dissipation_J:.6e}")


if __name__ == "__main__":
    main(sys.argv[1:])
