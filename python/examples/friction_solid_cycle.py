"""Oblique tangential load, unloading and reversal cycle of a T4 friction node.

    python3 friction_solid_cycle.py [CURVE.json] [FINAL.vtu]

Builds the tetrahedron with free apex (0, 0, 0) and fixed horizontal face at
z = 1, E = 3000 Pa, nu = 0. The apex contacts the fixed plane z = -0.2 m
(gap 0.2 m, mu = 0.25) and carries the oblique load (120, 160, -400) N scaled
by each fraction. A single `SolidModel.solve()` follows fractions 1/8, 1/4,
1/2, 1, 3/4, 1/2, 3/8 and 0: opening, closure and oblique sliding on the
Euclidean Coulomb disk, unloading with sticking, reversal and final opening.
The optional JSON file stores the per-step diagnostics (fraction, step,
contact and support reaction resultants, counts, dissipation, maximum
penetration and slip, force and moment balances, and per-node normal and
tangential force components, clearance, slip components and dissipation) and
the VTU file stores the final displacement, reaction and stress fields.
With one argument ending in `.vtu` the JSON is written to
friction_solid_cycle.json in the current directory; with one `.json` argument
the VTU is written beside it; no arguments use both default names.
"""

import json
import sys
from pathlib import Path

import catory

YOUNG = 3000.0
POISSON = 0.0
GAP_M = 0.2
MU = 0.25
FORCE_X_N = 120.0
FORCE_Y_N = 160.0
FORCE_Z_N = -400.0
FRACTIONS = (0.125, 0.25, 0.5, 1.0, 0.75, 0.5, 0.375, 0.0)
DEFAULT_JSON = "friction_solid_cycle.json"
DEFAULT_VTU = "friction_solid_cycle.vtu"


def make_model():
    mesh = catory.Mesh(
        [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
         (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)],
        [(0, 1, 2, 3)])
    model = catory.SolidModel(
        mesh, YOUNG, POISSON, fractions=FRACTIONS)
    model.clamp(1)
    model.clamp(2)
    model.clamp(3)
    model.friction(0, gap_m=GAP_M, mu=MU)
    model.force(0, fx=FORCE_X_N, fy=FORCE_Y_N, fz=FORCE_Z_N)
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
            "sum_ry_N": record.sum_ry_N,
            "sum_rz_N": record.sum_rz_N,
            "active": record.active,
            "open": record.open,
            "stick": record.stick,
            "slip_count": record.slip,
            "dissipation_J": record.dissipation_J,
            "cumulative_dissipation_J": record.cumulative_dissipation_J,
            "max_penetration_M": record.max_penetration_M,
            "max_slip_M": record.max_slip_M,
            "sum_fx_N": record.sum_fx_N,
            "sum_fy_N": record.sum_fy_N,
            "sum_fz_N": record.sum_fz_N,
            "sum_mx_Nm": record.sum_mx_Nm,
            "sum_my_Nm": record.sum_my_Nm,
            "sum_mz_Nm": record.sum_mz_Nm,
            "nodes": [
                {
                    "node": node.node,
                    "status": node.status,
                    "normal_N": node.normal_N,
                    "tangential_x_N": node.tangential_x_N,
                    "tangential_y_N": node.tangential_y_N,
                    "tangential_N": node.tangential_N,
                    "clearance_M": node.clearance_M,
                    "slip_x_M": node.slip_x_M,
                    "slip_y_M": node.slip_y_M,
                    "slip_M": node.slip_M,
                    "dissipation_J": node.dissipation_J,
                    "clearance_tol_M": node.clearance_tol_M,
                    "tangential_tol_M": node.tangential_tol_M,
                    "force_tol_N": node.force_tol_N,
                }
            ],
        })
    return history


def _paths(arguments):
    if len(arguments) == 0:
        return Path(DEFAULT_JSON), Path(DEFAULT_VTU)
    if len(arguments) == 1:
        first = Path(arguments[0])
        if first.suffix.lower() == ".json":
            return first, first.with_suffix(".vtu")
        return Path(DEFAULT_JSON), first
    if len(arguments) == 2:
        return Path(arguments[0]), Path(arguments[1])
    raise SystemExit(
        "usage: friction_solid_cycle.py [CURVE.json] [FINAL.vtu]")


def main(arguments):
    json_path, vtu_path = _paths(arguments)
    model, mesh = make_model()
    result = model.solve(timeout=5)
    history = fraction_curve(result)
    json_path.write_text(json.dumps(history, indent=2) + "\n",
                         encoding="utf-8")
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
