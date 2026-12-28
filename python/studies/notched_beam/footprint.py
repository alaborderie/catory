"""Sensitivity of AT2 damage to the driven nodes on the top face."""

import argparse
import json
import math
from pathlib import Path

from elastic import beam

AT2 = (100., 0.01, 1e-5)
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.)
TRAVEL = 1e-5


def probe(geometry, h, width, *, binary=None, direct=True, spectral=False):
    if not 0 <= width <= geometry["length"]:
        raise ValueError("loading width must lie within the beam")
    model, left, right, _, (a, b) = beam(geometry, h, at2=AT2, fractions=FRACTIONS,
                                            spectral=spectral)
    points = model.mesh.points
    pad = [i for i, (x, y) in enumerate(points)
           if y == geometry["height"] and abs(x) <= width / 2]
    crown = [i for i, (x, y) in enumerate(points)
             if y == geometry["notch_depth"] and abs(x) <= geometry["notch_width"] / 2]
    for i in pad:
        model.fix(i, uy=-TRAVEL)
    result = model.solve(binary=binary, direct=direct, timeout=30)
    history = []
    work = last_force = last_travel = 0.
    for step in result.fraction_history:
        nodes = step.nodes
        force = -math.fsum(nodes[i].ry_N for i in pad)
        travel = TRAVEL * step.fraction
        work += (travel - last_travel) * (force + last_force) / 2
        last_force, last_travel = force, travel
        worst = max(nodes, key=lambda n: n.damage)
        history.append(dict(
            travel_m=travel, force_N=force, cmod_m=nodes[b].ux_m - nodes[a].ux_m,
            left_N=nodes[left].ry_N, right_N=nodes[right].ry_N,
            tensile_pad_N=math.fsum(max(0., nodes[i].ry_N) for i in pad),
            max_damage=worst.damage, maximum_at_m=points[worst.node],
            crown_damage=max(nodes[i].damage for i in crown),
            pad_damage=max(nodes[i].damage for i in pad),
            support_damage=max(nodes[left].damage, nodes[right].damage),
            work_trapezoid_J=work, elastic_J=step.elastic_energy_J,
            fracture_J=step.fracture_energy_J))
    return dict(requested_width_m=width, driven_nodes=len(pad),
                driven_span_m=2 * max(abs(points[i][0]) for i in pad), history=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--binary")
    parser.add_argument("--pcg", action="store_true")
    parser.add_argument("--spectral", action="store_true")
    parser.add_argument("--h", type=float, default=0.01)
    parser.add_argument("--width", type=float, nargs="+", default=[0., .02, .04])
    args = parser.parse_args()
    record = json.loads(args.record.read_text(encoding="utf-8"))
    rows = [probe(record["geometry_m"], args.h, width,
                  binary=args.binary, direct=not args.pcg, spectral=args.spectral) for width in args.width]
    print(json.dumps(dict(specimen=record["specimen"], h_m=args.h,
                          at2=AT2, spectral=args.spectral, cases=rows), indent=2, allow_nan=False))
