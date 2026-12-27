#!/usr/bin/env python3
"""NAFEMS LE1 (elliptic membrane) with the plane-stress T3 solver, standard
library only. The solver is run as a black box. Definitions: README.md.

    python3 validation/le1/le1.py                      # ladder, JSON on stdout
    python3 validation/le1/le1.py --n 8 --write m.txt  # model only
"""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bending  # noqa: E402  output parser, timed runner, environment record

INNER = (2.0, 1.0)      # semi-axes of the inner ellipse, m
OUTER = (3.25, 2.75)    # semi-axes of the outer ellipse, m
THICKNESS = 0.1         # m
YOUNG, POISSON = 210e9, 0.3
PRESSURE = 10e6         # Pa, pulls the outer arc outwards
REFERENCE = 92.7e6      # Pa, published sigma_yy at D = (2, 0), rounded

# Original study criteria, not NAFEMS tolerances.
MAX_RESIDUAL = 1e-8     # residual, equilibrium and output consistency
MAX_ERROR = 0.01        # finest estimate against REFERENCE
ORDER = (1.5, 2.5)      # original hypothesis for the extrapolated value


def check_n(n):
    if n < 2:
        raise ValueError("n must be at least 2 (the estimate uses two cells across)")


def counts(n):
    check_n(n)
    nodes = (n + 1) * (2 * n + 1)
    return {"n_across": n, "n_around": 2 * n, "nodes": nodes, "elements": 4 * n * n,
            "dofs": 2 * nodes, "free_dofs": 2 * nodes - 2 * (n + 1)}


class Mesh:
    """n cells from the inner to the outer arc (index i), 2 n from y = 0 to x = 0
    (index j). Node (i, j) is at parameter t = j pi / (4 n) on the straight line
    between the inner and outer points of that t. Each cell is cut along
    (i, j) - (i + 1, j + 1)."""

    def __init__(self, n):
        c = counts(n)
        self.n, self.m = n, c["n_around"]
        self.nodes = []
        for j in range(self.m + 1):
            t = math.pi / 2 * j / self.m
            cos = 0.0 if j == self.m else math.cos(t)
            sin = math.sin(t)
            for i in range(n + 1):
                s = i / n
                self.nodes.append((((1 - s) * INNER[0] + s * OUTER[0]) * cos,
                                   ((1 - s) * INNER[1] + s * OUTER[1]) * sin))
        self.elements = []
        for j in range(self.m):
            for i in range(n):
                a = self.node(i, j)
                b, c_, d = self.node(i + 1, j), self.node(i + 1, j + 1), self.node(i, j + 1)
                self.elements += [(a, b, c_), (a, c_, d)]

    def node(self, i, j):
        return j * (self.n + 1) + i


def supports(mesh):
    """u_x = 0 on x = 0, u_y = 0 on y = 0."""
    held = {(mesh.node(i, mesh.m), 0): 0.0 for i in range(mesh.n + 1)}
    held.update({(mesh.node(i, 0), 1): 0.0 for i in range(mesh.n + 1)})
    return held


def loads(mesh):
    """Consistent nodal forces of the pressure on the straight edges of the outer
    arc: each end of an edge (dx, dy), taken counterclockwise, gets
    p t (dy, -dx) / 2."""
    forces = {}
    for j in range(mesh.m):
        a, b = mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)
        dx = mesh.nodes[b][0] - mesh.nodes[a][0]
        dy = mesh.nodes[b][1] - mesh.nodes[a][1]
        for node in (a, b):
            for axis, value in enumerate((dy, -dx)):
                forces[node, axis] = forces.get((node, axis), 0.0) + PRESSURE * THICKNESS * value / 2
    return forces


def write_model(mesh, out):
    out.write(f"thickness {THICKNESS!r}\nmaterial {YOUNG!r} {POISSON!r}\n")
    for i, (x, y) in enumerate(mesh.nodes, 1):
        out.write(f"node {i} {x!r} {y!r}\n")
    for i, (a, b, c) in enumerate(mesh.elements, 1):
        out.write(f"element {i} {a + 1} {b + 1} {c + 1}\n")
    for (node, axis), value in supports(mesh).items():
        out.write(f"fix {node + 1} {'xy'[axis]} {value!r}\n")
    for (node, axis), value in loads(mesh).items():
        out.write(f"force {node + 1} {'xy'[axis]} {value!r}\n")


def estimates(mesh, stress):
    """sigma_yy at D from element stresses, in Pa. `extrapolated` is the estimate
    of this benchmark: the mean of the two triangles of a cell, for the first two
    cells on y = 0, extrapolated linearly in i to the inner arc. `corner_cell` is
    the plain mean of the two triangles that touch D."""
    def cell(i):
        return (stress[2 * i][1] + stress[2 * i + 1][1]) / 2
    return {"extrapolated": 1.5 * cell(0) - 0.5 * cell(1), "corner_cell": cell(0)}


def evaluate(mesh, u, reaction, stress):
    """Everything recomputed here from the printed displacements."""
    if len(u) != 2 * len(mesh.nodes) or len(reaction) != len(u) or len(stress) != len(mesh.elements):
        raise ValueError("solution does not match the mesh")
    if not all(map(math.isfinite, (*u, *reaction, *(v for s in stress for v in s)))):
        raise ValueError("non-finite number in the solution")
    c = YOUNG / (1 - POISSON ** 2)
    shear = YOUNG / (2 * (1 + POISSON))
    internal = [0.0] * len(u)
    mismatch = energy = 0.0
    for tri, given in zip(mesh.elements, stress):
        (x1, y1), (x2, y2), (x3, y3) = (mesh.nodes[n] for n in tri)
        det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        if not det > 0:
            raise ValueError("inverted element")
        area = det / 2
        grad = (((y2 - y3) / det, (x3 - x2) / det),
                ((y3 - y1) / det, (x1 - x3) / det),
                ((y1 - y2) / det, (x2 - x1) / det))
        ux = [u[2 * n] for n in tri]
        uy = [u[2 * n + 1] for n in tri]
        exx = sum(g[0] * v for g, v in zip(grad, ux))
        eyy = sum(g[1] * v for g, v in zip(grad, uy))
        gxy = sum(g[1] * a + g[0] * b for g, a, b in zip(grad, ux, uy))
        sxx, syy, sxy = c * (exx + POISSON * eyy), c * (eyy + POISSON * exx), shear * gxy
        for g, n in zip(grad, tri):
            internal[2 * n] += THICKNESS * area * (g[0] * sxx + g[1] * sxy)
            internal[2 * n + 1] += THICKNESS * area * (g[1] * syy + g[0] * sxy)
        energy += THICKNESS * area * (sxx * exx + syy * eyy + sxy * gxy) / 2
        mismatch = max(mismatch, abs(given[0] - sxx), abs(given[1] - syy), abs(given[2] - sxy))

    force = [0.0] * len(u)
    for (node, axis), value in loads(mesh).items():
        force[2 * node + axis] = value
    fixed = supports(mesh)
    held_dofs = {2 * n + a for n, a in fixed}
    free = [d for d in range(len(u)) if d not in held_dofs]
    residual = (math.hypot(*(internal[d] - force[d] for d in free))
                / math.hypot(*(force[d] for d in free)))
    held = {d: internal[d] - force[d] for d in held_dofs}
    total = list(force)
    for d, value in held.items():
        total[d] += value
    # Resultant of the pressure on any curve from (3.25, 0) to (0, 2.75).
    fx, fy = PRESSURE * THICKNESS * OUTER[1], PRESSURE * THICKNESS * OUTER[0]
    scale = math.hypot(fx, fy)
    reported = estimates(mesh, stress)
    work = math.fsum(f * v for f, v in zip(force, u)) / 2
    return {
        "prescribed_u_error_max_m": max(abs(u[2 * n + a] - v) for (n, a), v in fixed.items()),
        "true_relative_residual": residual,
        "applied_resultant_error": math.hypot(math.fsum(force[0::2]) - fx,
                                              math.fsum(force[1::2]) - fy) / scale,
        "reaction_resultant_error": math.hypot(
            math.fsum(reaction[d] for d in held_dofs if d % 2 == 0) + fx,
            math.fsum(reaction[d] for d in held_dofs if d % 2 == 1) + fy) / scale,
        "reported_reaction_gap": max(abs(reaction[d] - v) for d, v in held.items()) / scale,
        "free_reaction_gap": max(abs(reaction[d] - (internal[d] - force[d])) for d in free) / scale,
        "sum_fx": abs(math.fsum(total[0::2])) / scale,
        "sum_fy": abs(math.fsum(total[1::2])) / scale,
        "sum_mz": abs(math.fsum(x * total[2 * n + 1] - y * total[2 * n]
                                for n, (x, y) in enumerate(mesh.nodes))) / (scale * OUTER[0]),
        "stress_vs_displacement_max_over_pressure": mismatch / PRESSURE,
        "strain_energy_J": energy,
        "energy_vs_load_work": abs(energy - work) / work,
        "sigma_yy_D_Pa": reported["extrapolated"],
        "error_vs_reference": reported["extrapolated"] / REFERENCE - 1,
        "sigma_yy_D_corner_cell_Pa": reported["corner_cell"],
        "corner_cell_error_vs_reference": reported["corner_cell"] / REFERENCE - 1,
    }


CHECKS = ("true_relative_residual", "applied_resultant_error", "reaction_resultant_error",
          "reported_reaction_gap", "sum_fx", "sum_fy", "sum_mz",
          "stress_vs_displacement_max_over_pressure", "energy_vs_load_work")


def add_orders(levels):
    """Observed orders of both values at D from three successive meshes, n
    doubling each time; no reference value enters. `corner_limit_Pa` is the
    first-order Richardson limit of the corner-cell value, a diagnostic only."""
    for a, b, c in zip(levels, levels[1:], levels[2:]):
        if not (b["n_across"] == 2 * a["n_across"] and c["n_across"] == 2 * b["n_across"]):
            continue
        for name, key in (("estimate_order", "sigma_yy_D_Pa"),
                          ("corner_order", "sigma_yy_D_corner_cell_Pa")):
            first, second = b[key] - a[key], c[key] - b[key]
            c[name] = math.log2(first / second) if first * second > 0 else None
        c["corner_limit_Pa"] = 2 * c["sigma_yy_D_corner_cell_Pa"] - b["sigma_yy_D_corner_cell_Pa"]


def verdict(levels, *, historical=False):
    """Reasons to reject a refinement study; empty when it passes."""
    if len(levels) < 3:
        return ["fewer than three meshes: no observed order"]
    failures = []
    derived = [{"n_across": row["n_across"], "sigma_yy_D_Pa": row["sigma_yy_D_Pa"],
                "sigma_yy_D_corner_cell_Pa": row["sigma_yy_D_corner_cell_Pa"]} for row in levels]
    add_orders(derived)
    for level, recomputed in zip(levels, derived):
        where = f"n={level['n_across']}"
        recomputed["error_vs_reference"] = level["sigma_yy_D_Pa"] / REFERENCE - 1
        recomputed["corner_cell_error_vs_reference"] = level["sigma_yy_D_corner_cell_Pa"] / REFERENCE - 1
        for key in ("error_vs_reference", "corner_cell_error_vs_reference", "estimate_order",
                    "corner_order", "corner_limit_Pa"):
            if level.get(key) != recomputed.get(key):
                failures.append(f"{where}: inconsistent {key}")
        if not historical or "free_reaction_gap" in level:
            if not 0 <= level.get("free_reaction_gap", math.inf) <= MAX_RESIDUAL:
                failures.append(f"{where}: invalid free reaction")
        for key, value in level.items():
            if isinstance(value, float) and not math.isfinite(value):
                failures.append(f"{where}: {key} is not finite")
        if level["prescribed_u_error_max_m"] != 0.0:
            failures.append(f"{where}: a prescribed displacement is not exact")
        failures += [f"{where}: {key} = {level[key]:.3e}" for key in CHECKS
                     if not 0 <= level[key] <= MAX_RESIDUAL]
    order = derived[-1].get("estimate_order")
    if order is None or not ORDER[0] <= order <= ORDER[1]:
        failures.append(f"extrapolated self-convergence order {order}, expected {ORDER[0]} to {ORDER[1]}")
    error = levels[-1]["error_vs_reference"]
    if not abs(error) <= MAX_ERROR:
        failures.append(f"finest estimate differs from the reference by {error:+.2%}")
    return failures


def measure(binary, n, repeat):
    mesh = Mesh(n)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        model = folder / "model.txt"
        with open(model, "w") as f:
            write_model(mesh, f)
        runs, digests = [], set()
        for _ in range(repeat):
            out, cost = bending.run_solver(binary, model, folder)
            runs.append(cost)
            digests.add(hashlib.sha256(out.read_bytes()).hexdigest())
        with open(out) as f:
            u, reaction, stress, solver = bending.read_output(f)
        level = {**counts(n), **evaluate(mesh, u, reaction, stress)}
        if (solver["dofs_total"], solver["dofs_free"]) != (level["dofs"], level["free_dofs"]):
            raise RuntimeError(f"solver reports other dof counts: {solver}")
        level["solver_iterations"] = solver["iterations"]
        level["solver_reported_residual"] = solver["relative_residual"]
        level["identical_output_across_runs"] = len(digests) == 1
        for key in ("wall_s", "cpu_s", "peak_rss_MiB"):
            values = sorted(r[key] for r in runs)
            level[key] = {"median": values[len(values) // 2], "min": values[0], "max": values[-1]}
        level["model_bytes"] = model.stat().st_size
    return level


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128, 256],
                        help="cells across the membrane (2 n around the quarter)")
    parser.add_argument("--repeat", type=int, default=3, help="timed runs per mesh")
    parser.add_argument("--binary", type=Path, default=bending.ROOT / "build" / "plane")
    parser.add_argument("--json", type=Path, help="also write the report to this file")
    parser.add_argument("--write", type=Path, help="write the model of the first --n and stop")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if sorted(set(args.n)) != args.n or args.n[0] < 2:
        parser.error("--n must be strictly increasing, at least 2")
    if args.write:
        with open(args.write, "w") as f:
            write_model(Mesh(args.n[0]), f)
        return 0
    binary = args.binary.resolve()
    load_before = os.getloadavg()
    levels = []
    for n in args.n:
        levels.append(measure(binary, n, args.repeat))
        add_orders(levels)
        last = levels[-1]
        print(f"n={n} dofs={last['dofs']} sigma_yy_D={last['sigma_yy_D_Pa'] / 1e6:.4f} MPa "
              f"error={last['error_vs_reference']:+.3%} wall={last['wall_s']['median']}s",
              file=sys.stderr, flush=True)
    failures = verdict(levels)
    report = {
        "case": {"name": "NAFEMS LE1, elliptic membrane, plane stress, T3",
                 "inner_semi_axes_m": INNER, "outer_semi_axes_m": OUTER,
                 "thickness_m": THICKNESS, "young_Pa": YOUNG, "poisson": POISSON,
                 "outward_pressure_Pa": PRESSURE, "reference_sigma_yy_D_Pa": REFERENCE},
        "limits": {"max_residual": MAX_RESIDUAL, "max_error_vs_reference": MAX_ERROR,
                   "estimate_order": ORDER},
        "environment": bending.environment(binary),
        "repeat": args.repeat,
        "load_average_before_after": [[round(v, 1) for v in load_before],
                                      [round(v, 1) for v in os.getloadavg()]],
        "levels": levels,
        "failures": failures,
        "passed": not failures,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text, end="")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
