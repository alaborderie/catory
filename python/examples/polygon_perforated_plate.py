"""Steady conduction in an L-plate with two rectangular cutouts.

Prescribe T = 20 + 3x - 2y degC on all three contours (coordinates in m).
With k = 50 W/(m K) and thickness 0.04 m, q = (-150, 100) W/m^2.

    python3 polygon_perforated_plate.py [OUTPUT.vtu]
"""

from collections import defaultdict
from fractions import Fraction
import math
import sys

import catory
from catory.polygon import polygon_with_holes

OUTER = ((0, 0), (8, 0), (8, 3), (5, 3), (5, 5), (0, 5))
HOLES = (
    ((1, 1), (1, 4), (2, 4), (2, 1)),
    ((4, 1), (4, 2), (7, 2), (7, 1)),
)
REFINE = 2


def exact_reactions():
    """Integrate the entering heat on the original contours, solid on the left."""
    reactions = defaultdict(Fraction)
    steps = 2**REFINE
    for ring in (OUTER, *HOLES):
        for (x, y), (a, b) in zip(ring, ring[1:] + ring[:1]):
            dx, dy = Fraction(a - x, steps), Fraction(b - y, steps)
            # k * thickness = 2 W/K. Each endpoint receives half the heat.
            for i in range(steps + 1):
                weight = 1 if i in (0, steps) else 2
                reactions[x + i * dx, y + i * dy] += weight * (3 * dy + 2 * dx)
    return reactions


def check_error(name, values, expected, tolerance):
    if len(values) != len(expected):
        raise ValueError(f"{name}: wrong number of values")
    errors = [abs(a - b) for a, b in zip(values, expected)]
    if not all(error <= tolerance for error in errors):
        raise ValueError(f"{name}: maximum error {max(errors)} exceeds {tolerance}")
    return max(errors)


def main():
    mesh = polygon_with_holes(OUTER, HOLES, refine=REFINE)
    model = catory.ThermalModel(mesh, conductivity=50.0, thickness=0.04, temperature_unit="degC")
    temperatures = [20 + 3*x - 2*y for x, y in mesh.points]
    exact = exact_reactions()
    if {tuple(mesh.points[i]) for i in mesh.nodes("boundary")} != set(exact):
        raise ValueError("Unexpected boundary nodes")
    reactions = [exact.get(tuple(point), 0) for point in mesh.points]
    for node in mesh.nodes("boundary"):
        model.temperature(node, temperatures[node])

    area = math.fsum(mesh.signed_measure(i) for i in range(len(mesh.cells)))
    check_error("area", [area], [28], 1e-12)
    print(f"nodes={len(mesh.points)} cells={len(mesh.cells)} area={area:g} m^2")
    cg = model.solve(direct=False)
    direct = model.solve(direct=True)
    for result in (cg, direct):
        t, q = result.temperature, result.reaction
        dt = check_error("temperature", t, temperatures, 1e-7)
        dq = check_error("reaction", q, reactions, 1e-6)
        df = check_error("flux", [v for row in result.flux for v in row],
                         [-150, 100] * len(mesh.cells), 1e-4)
        heat = math.fsum(q)
        mx = math.fsum(x*r for (x, y), r in zip(mesh.points, q))
        my = math.fsum(y*r for (x, y), r in zip(mesh.points, q))
        power = math.fsum(value*r for value, r in zip(t, q))
        check_error("balances", [heat, mx, my, power], [0, 168, -112, 728], 1e-5)
        print(f"{result.method}: max errors T={dt:.3e} degC, flux={df:.3e} W/m^2, Q={dq:.3e} W")
        print(f"  heat={heat:.3e} W, moments=({mx:.8f}, {my:.8f}) W m, T.Q={power:.8f} W degC")

    check_error("CG vs LDLT temperature", cg.temperature, direct.temperature, 1e-7)
    check_error("CG vs LDLT reaction", cg.reaction, direct.reaction, 1e-6)
    check_error("CG vs LDLT flux", [v for row in cg.flux for v in row],
                [v for row in direct.flux for v in row], 1e-4)
    path = sys.argv[1] if len(sys.argv) > 1 else "polygon_perforated_plate.vtu"
    direct.write_vtu(path)
    print(f"vtu={path}")


if __name__ == "__main__":
    main()
