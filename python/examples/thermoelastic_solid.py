#!/usr/bin/env python3
"""Example: unidirectional 3D T4 conduction -> linear elasticity coupling.

Runs the real `thermal` and `solid` binaries on the same 2-T4 bipyramid mesh:
- Steady conduction (k = 15 W/(m K)) with base OXY held at 28 degC and
  compensated entering fluxes on oblique faces XYA and XYB (800 K/m gradient).
- Linear 3D thermoelasticity (E = 200 GPa, nu = 0.3, T_ref = 20 degC) with
  global alpha = 12e-6 / K and element 2 override alpha = 6e-6 / K.
"""

import math
import os
import sys

import catory


def main():
    thermal_bin = os.environ.get("THERMAL_BINARY")
    solid_bin = os.environ.get("SOLID_BINARY")

    points = [
        (0.0, 0.0, 0.0),    # O
        (0.06, 0.0, 0.0),   # X
        (0.0, 0.06, 0.0),   # Y
        (0.0, 0.0, 0.12),   # A
        (0.0, 0.0, -0.06),  # B
    ]
    cells = [(0, 1, 2, 3), (0, 2, 1, 4)]
    groups = {
        "base": [(0, 1, 2)],
        "face_xya": [(1, 2, 3)],
        "face_xyb": [(1, 2, 4)],
    }
    mesh = catory.Mesh(points, cells, groups)

    k, grad, L = 15.0, 800.0, 0.06
    q_xya = (k * grad) / math.sqrt(1.0 + 2.0 * (0.12 / L) ** 2)
    q_xyb = -(k * grad) / math.sqrt(1.0 + 2.0 * (-0.06 / L) ** 2)

    tmodel = catory.ThermalModel(mesh, conductivity=k, temperature_unit="degC")
    tmodel.temperature("base", 28.0)
    tmodel.flux("face_xya", q_xya)
    tmodel.flux("face_xyb", q_xyb)
    thermal_res = tmodel.solve(binary=thermal_bin, direct=True)

    smodel = catory.SolidModel(mesh, 200e9, 0.3)
    smodel.fix("base", 0.0, 0.0, 0.0)
    smodel.thermal_expansion(
        thermal_res, alpha=12e-6, reference=20.0, unit="degC",
        element_alpha={1: 6e-6},
    )
    solid_res = smodel.solve(binary=solid_bin, direct=True)

    print("3D T4 thermoelastic bipyramid:")
    print(f"  T(A) = {thermal_res.temperature[3]:.3f} degC, T(B) = {thermal_res.temperature[4]:.3f} degC")
    print(f"  OXYA sxx = {solid_res.stress[0][0] / 1e6:.6f} MPa, OYXB sxx = {solid_res.stress[1][0] / 1e6:.6f} MPa")
    print(f"  Rx(X) = {solid_res.reaction[1][0]:.3f} N, Ry(Y) = {solid_res.reaction[2][1]:.3f} N")
    if len(sys.argv) > 1:
        solid_res.write_vtu(sys.argv[1])


if __name__ == "__main__":
    main()
