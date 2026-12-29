#!/usr/bin/env python3
"""Reproducible end-to-end proof for both laws and net-volume formulations.

Standard library only.  The model data and loading are defined here as input;
no oracle value is used to build the model or to steer the solver.  The canonical
tie2d comparator checks all eight steps of the elastic-concrete and
Mazars-concrete ties against the unchanged reference with mandatory right-edge
nodal reactions on every step.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REINFORCED = HERE.parents[1]
sys.path.insert(0, str(REINFORCED))
sys.path.insert(0, str(REINFORCED / "validation" / "tie2d_compare"))
import pilot  # noqa: E402
import tie2d_adapter  # noqa: E402
import comparator  # noqa: E402


def build_model(formulation, concrete=None):
    nx, ny = 4, 3
    width, height, thickness = 0.8, 0.15, 0.1
    nodes = [(width * i / nx, height * j / ny)
             for j in range(ny + 1) for i in range(nx + 1)]
    triangles = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            n1 = n0 + 1
            n2 = n0 + (nx + 1)
            n3 = n2 + 1
            triangles.extend(((n0, n1, n3), (n0, n3, n2)))
    rebar = pilot.Rebar(3.0e-4, 0.0, 0.075, 0.8, 0.075)
    fixed = ((0, 0), (5, 0), (10, 0), (15, 0), (0, 1))
    driven = ((4, 0), (9, 0), (14, 0), (19, 0))
    if concrete is None:
        concrete = pilot.ElasticConcrete(30e9, 0.0)
    return pilot.CoupledTieModel(
        concrete,
        pilot.Steel(210e9, 500e6, 2e9),
        thickness, formulation, nodes, triangles, rebar, fixed, driven,
    )


LOADS_BY_LAW = {
    "elastic_concrete_ep_steel": (
        0.0, 0.0008, 0.0016, 0.0024, 0.0032, 0.0016, 0.0, 0.0024
    ),
    "mazars_tension_concrete_ep_steel": (
        0.0, 4.0e-5, 2.0e-4, 8.0e-4, 2.4e-3, 3.2e-3, 8.0e-4, 0.0
    ),
}
CONCRETE_BY_LAW = {
    "elastic_concrete_ep_steel": lambda: pilot.ElasticConcrete(30e9, 0.0),
    "mazars_tension_concrete_ep_steel": lambda: pilot.MazarsConcrete(
        30e9, 0.0, 1e-4, 0.8, 10000.0
    ),
}


def worst_error_ratio(report):
    worst = 0.0
    checks = list(report.history_checks)
    for step in report.steps:
        checks.extend(step.checks)
    for check in checks:
        if check.abs_error is not None and check.tolerance and check.tolerance > 0:
            worst = max(worst, check.abs_error / check.tolerance)
    return worst


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=None)
    args = parser.parse_args(argv)
    reference = comparator.load_reference()
    failures = 0
    for law, loads in LOADS_BY_LAW.items():
        concrete = CONCRETE_BY_LAW[law]()
        for formulation in ("local_net_volume", "uniform_smeared_net"):
            model = build_model(formulation, concrete)
            result = pilot.solve_coupled_tie(model, loads, binary=args.binary)
            payload = tie2d_adapter.build_history_payload(result)
            report = comparator.compare_history(
                payload,
                reference=reference,
                require_right_nodal_reactions_all_steps=True,
            )
            max_residual = max(step["max_free_residual_N"]
                               for step in payload["steps"])
            max_balance = max(abs(step["energy_balance_error_J"])
                              for step in payload["steps"])
            status = "PASS" if report.passed else "FAIL"
            print(
                f"{status} law={report.law} formulation={formulation} "
                f"steps={len(report.steps)} checks={sum(len(s.checks) for s in report.steps)} "
                f"failures={len(report.failures)} "
                f"max_free_residual_N={max_residual:.6g} "
                f"max_energy_balance_J={max_balance:.6g} "
                f"worst_err_over_tol={worst_error_ratio(report):.6g}"
            )
            if not report.passed:
                failures += 1
                for check in report.failures[:20]:
                    print("  " + check.message)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
