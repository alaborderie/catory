"""L-bracket affine patch test using `catory.polygon` and the real `plane` solver.

Domain: L = [0, 3] x [0, 1] U [0, 1] x [1, 2] m (area 4 m^2).
Plane stress: E = 30 GPa, nu = 0.2, thickness = 0.04 m.
Prescribed boundary displacement:
    u(x, y) = (3 x + 2 y) * 1e-5 m
    v(x, y) = (x - 2 y) * 1e-5 m
Exact constant stress:
    sigma_xx =  812 500 Pa
    sigma_yy = -437 500 Pa
    sigma_xy =  375 000 Pa
Exact strain energy: 3.55 J.

    python3 polygon_l_bracket.py [OUTPUT.vtu]
"""

import math
import sys

import catory
from catory.polygon import polygon

L_BRACKET = (
    (0.0, 0.0),
    (3.0, 0.0),
    (3.0, 1.0),
    (1.0, 1.0),
    (1.0, 2.0),
    (0.0, 2.0),
)
E = 30e9
NU = 0.2
THICKNESS = 0.04
K = 1e-5
SIGMA_XX = 812_500.0
SIGMA_YY = -437_500.0
SIGMA_XY = 375_000.0
EXACT_ENERGY_J = 3.55


def main():
    mesh = polygon(L_BRACKET, refine=2)
    model = catory.PlaneModel(mesh, young=E, poisson=NU, thickness=THICKNESS)
    for node in mesh.nodes("boundary"):
        x, y = mesh.points[node]
        model.fix(node, ux=(3.0 * x + 2.0 * y) * K, uy=(x - 2.0 * y) * K)

    result = model.solve(direct=True)

    area = math.fsum(mesh.signed_measure(i) for i in range(len(mesh.cells)))
    max_stress_err = max(
        max(abs(sxx - SIGMA_XX), abs(syy - SIGMA_YY), abs(sxy - SIGMA_XY))
        for sxx, syy, sxy in result.stress
    )

    exp_rx = [0.0] * len(mesh.points)
    exp_ry = [0.0] * len(mesh.points)
    for u, v in mesh.group("boundary"):
        x0, y0 = mesh.points[u]
        x1, y1 = mesh.points[v]
        fx = THICKNESS * (SIGMA_XX * (y1 - y0) - SIGMA_XY * (x1 - x0))
        fy = THICKNESS * (SIGMA_XY * (y1 - y0) - SIGMA_YY * (x1 - x0))
        exp_rx[u] += 0.5 * fx
        exp_ry[u] += 0.5 * fy
        exp_rx[v] += 0.5 * fx
        exp_ry[v] += 0.5 * fy

    max_reaction_err = max(
        max(abs(rx - ex), abs(ry - ey))
        for (rx, ry), ex, ey in zip(result.reaction, exp_rx, exp_ry)
    )
    energy = 0.5 * math.fsum(
        u[0] * r[0] + u[1] * r[1]
        for u, r in zip(result.displacement, result.reaction)
    )

    out_path = sys.argv[1] if len(sys.argv) > 1 else "polygon_l_bracket.vtu"
    result.write_vtu(out_path)

    print(f"nodes={len(mesh.points)} cells={len(mesh.cells)} area={area:.12f} m^2")
    print(f"max stress error={max_stress_err:.3e} Pa")
    print(f"max nodal reaction error={max_reaction_err:.3e} N")
    print(f"strain energy={energy:.12f} J (exact {EXACT_ENERGY_J:.12f} J)")
    print(f"vtu={out_path}")


if __name__ == "__main__":
    main()
