#!/usr/bin/env python3
"""Uniaxial traction on a connected T4 cube: model generator and independent checker.

    python3 -I tension.py generate N MODEL
    python3 -I tension.py verify MODEL OUTPUT

The cube [0, L]^3 has N cells per side, six tetrahedra per cell, interior nodes
moved at random (fixed seed). Symmetry planes hold ux at x=0, uy at y=0, uz at
z=0, all at zero. The traction SIGMA pulls the face x=L. The exact solution is
u = SIGMA / E * (x, -nu y, -nu z), linear, so T4 elements represent it exactly.

`verify` reads only the two files. It streams them and keeps a fixed number of
values per node, none per element except what union-find needs on the nodes.
It shares no code with the solver.

Every line of both files must be one it understands, every number must be finite,
and the checker recomputes physical fields, equilibrium and the free residual.
The iteration count comes from the solver. The final fields alone cannot verify it.
"""

import json
import math
import random
import sys
from array import array

SIDE = 1.0  # m
SIGMA = 1e8  # Pa
YOUNG = 210e9  # Pa
POISSON = 0.3
JITTER = 0.1  # share of the cell size, on each coordinate of an interior node
SEED = 1

# Largest accepted values, all relative.
LIMITS = {
    "free_residual": 1e-8,         # ||K u - f|| / ||f|| on free dofs, the solver's contract
    "displacement_max": 1e-6,      # max |u - exact| / max |exact|
    "stress_exact": 1e-5,          # max |stress - exact| / SIGMA
    "stress_recomputed": 1e-7,     # max |printed stress - stress of printed u| / SIGMA
    "reaction_recomputed": 1e-7,   # max |printed reaction - (K u - f)| / largest nodal load
    "reaction_exact": 1e-5,        # max |support reaction - exact| / largest nodal load
    "force_balance": 1e-7,         # |loads + reactions| / (SIGMA L^2)
    "moment_balance": 1e-7,        # |their moment| / (SIGMA L^3)
    "volume": 1e-10,               # |sum of element volumes - L^3| / L^3
    "load": 1e-10,                 # max |file load - traction integral| / largest nodal load
}


def generate(n, path):
    """Writes the model with n cells per side."""
    side, h, m = SIDE, SIDE / n, n + 1
    draw = random.Random(SEED).random
    load = {}
    with open(path, "w") as out:
        out.write(f"material {YOUNG!r} {POISSON!r}\n")
        for k in range(m):
            for j in range(m):
                for i in range(m):
                    point = [i * side / n, j * side / n, k * side / n]
                    if 0 < i < n and 0 < j < n and 0 < k < n:
                        point = [c + JITTER * h * (2 * draw() - 1) for c in point]
                    out.write(f"node {i + m * (j + m * k) + 1} {point[0]!r} {point[1]!r} {point[2]!r}\n")
        steps = (1, m, m * m)
        orders = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
        element = 0
        for k in range(n):
            for j in range(n):
                for i in range(n):
                    first = i + m * (j + m * k) + 1
                    for a, b, c in orders:
                        element += 1
                        second = first + steps[a]
                        third = second + steps[b]
                        out.write(f"element {element} {first} {second} {third} {third + steps[c]}\n")
        for axis in range(3):
            for q in range(m):
                for p in range(m):
                    index = [p, q]
                    index.insert(axis, 0)
                    i, j, k = index
                    out.write(f"fix {i + m * (j + m * k) + 1} {'xyz'[axis]} 0\n")
        # Face x=L: two triangles per cell, on the diagonal the tetrahedra use.
        share = SIGMA * (h * h / 2) / 3
        for k in range(n):
            for j in range(n):
                a = n + m * (j + m * k) + 1
                for triangle in ((a, a + m, a + m + m * m), (a, a + m * m, a + m + m * m)):
                    for node in triangle:
                        load[node] = load.get(node, 0.0) + share
        for node in sorted(load):
            out.write(f"force {node} x {load[node]!r}\n")


class Rejected(Exception):
    """The files do not show a solved traction problem."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def number(text):
    """A finite decimal number. NaN must not pass: max() and comparisons drop it."""
    require(text.isascii() and "_" not in text, f"not a number: {text!r}")
    value = float(text)
    require(math.isfinite(value), f"non-finite value {text!r}")
    return value


def whole(text):
    require(text.isascii() and text.isdigit(), f"not a whole number: {text!r}")
    return int(text)


def index(text, count, what):
    """The 0-based index of a 1-based id, refused outside 1..count."""
    value = whole(text)
    require(1 <= value <= count, f"{what} {text} does not exist")
    return value - 1


def von_mises(xx, yy, zz, xy, yz, zx):
    return math.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy * xy + yz * yz + zx * zx))


NODE_COLUMNS = "# node id x_m y_m z_m ux_m uy_m uz_m rx_N ry_N rz_N"
ELEMENT_COLUMNS = "# element id sxx_Pa syy_Pa szz_Pa sxy_Pa syz_Pa szx_Pa von_mises_Pa"
RESULTANTS = ("sum_fx_N", "sum_fy_N", "sum_fz_N", "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm")


def read_header(output):
    """The five comment lines that open the output, in the solver's order."""
    lines = [next(output, "").split() for _ in range(5)]
    title, dofs, solver, equilibrium, columns = lines
    require(len(title) == 9 and title[:4] == ["#", "catory", "solid:", "nodes"]
            and title[5] == "elements" and title[7] == "dofs", "bad title line in the output")
    require(len(dofs) == 6 and dofs[:3] == ["#", "dofs", "total"] and dofs[4] == "free",
            "bad dof count line in the output")
    methods = {("cg", "jacobi"): 8, ("ldlt", "rcm"): 10}
    require(solver[:2] == ["#", "solver"] and len(solver) == methods.get(tuple(solver[2:4]))
            and solver[4] == "iterations" and solver[6] == "relative_residual", "bad solver line in the output")
    iterations, residual = whole(solver[5]), number(solver[7])
    if solver[2] == "ldlt":
        require(solver[8] == "factor_bytes" and whole(solver[9]) > 0, "bad solver line in the output")
    require(0 <= residual <= LIMITS["free_residual"],
            f"declared residual {residual:.3e} is above {LIMITS['free_residual']:.0e}")
    require(len(equilibrium) == 14 and equilibrium[:2] == ["#", "equilibrium"]
            and tuple(equilibrium[2::2]) == RESULTANTS, "bad equilibrium line in the output")
    require(columns == NODE_COLUMNS.split(), "bad node column line in the output")
    return {
        "nodes": whole(title[4]), "elements": whole(title[6]), "dofs": whole(title[8]),
        "total": whole(dofs[3]), "free": whole(dofs[5]), "iterations": iterations,
        "solver": " ".join(solver[2:]), "declared_residual": residual,
        "resultants": [number(v) for v in equilibrium[3::2]],
    }


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def zeros(count):
    return array("d", bytes(8 * count))


def root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def verify(model_path, output_path):
    """Returns the measured figures, or raises Rejected."""
    with open(output_path) as output, open(model_path) as model:
        return _verify(model, output)


def _verify(model, output):
    xyz, u, reaction = array("d"), array("d"), array("d")
    header = read_header(output)
    for line in output:
        f = line.split()
        if f == ELEMENT_COLUMNS.split():
            break
        require(len(f) == 11 and f[0] == "node" and f[1] == str(len(u) // 3 + 1), "bad node line in the output")
        values = [number(v) for v in f[2:]]
        xyz.extend(values[0:3])
        u.extend(values[3:6])
        reaction.extend(values[6:9])
    else:
        raise Rejected("output element lines are missing")
    nodes = len(u) // 3
    require(nodes > 0, "output has no node")

    internal, load, integral = zeros(3 * nodes), zeros(3 * nodes), zeros(3 * nodes)
    fixed = bytearray(3 * nodes)
    parent = array("q", range(nodes))
    used = bytearray(nodes)
    low = [min(xyz[a::3]) for a in range(3)]
    high = [max(xyz[a::3]) for a in range(3)]
    side = high[0]
    require(low == [0.0] * 3 and high == [SIDE] * 3, "the domain is not the cube of the case")

    material = None
    seen_nodes = elements = 0
    volumes, part = 0.0, []
    stress_exact = stress_recomputed = 0.0
    for line in model:
        f = line.split()
        if not f:
            continue
        arity = {"material": 3, "node": 5, "element": 6, "fix": 4, "force": 4}.get(f[0])
        require(arity is not None, f"unknown statement {f[0]!r}")
        require(len(f) == arity, f"bad {f[0]} line in the model")
        if f[0] == "material":
            require(material is None, "material is given twice")
            material = number(f[1]), number(f[2])
            require(material == (YOUNG, POISSON), "the material is not the one of the case")
            young, nu = material
            shear = young / (2 * (1 + nu))
            lame = young * nu / ((1 + nu) * (1 - 2 * nu))
        elif f[0] == "node":
            i = seen_nodes
            require(f[1] == str(i + 1) and i < nodes, "model and output disagree on the nodes")
            require([number(v) for v in f[2:5]] == list(xyz[3 * i:3 * i + 3]), "output coordinates differ from the model")
            seen_nodes += 1
        elif f[0] == "element":
            require(material is not None and seen_nodes == nodes, "material and nodes must come before elements")
            elements += 1
            require(f[1] == str(elements), "element ids are not 1, 2, 3, ... in order")
            corner = [index(v, nodes, "node") for v in f[2:6]]
            p = [xyz[3 * c:3 * c + 3] for c in corner]
            e1, e2, e3 = ([p[i][a] - p[0][a] for a in range(3)] for i in (1, 2, 3))
            n1, n2, n3 = cross(e2, e3), cross(e3, e1), cross(e1, e2)
            det = e1[0] * n1[0] + e1[1] * n1[1] + e1[2] * n1[2]
            require(det != 0.0, "flat element")
            volume = abs(det) / 6
            part.append(volume)
            if len(part) == 4096:
                volumes += math.fsum(part)
                part.clear()
            gradient = [None, [v / det for v in n1], [v / det for v in n2], [v / det for v in n3]]
            gradient[0] = [-(gradient[1][a] + gradient[2][a] + gradient[3][a]) for a in range(3)]
            d = [[0.0] * 3 for _ in range(3)]  # d[a][b] = du_a / dx_b
            for c, g in zip(corner, gradient):
                for a in range(3):
                    value = u[3 * c + a]
                    d[a][0] += value * g[0]
                    d[a][1] += value * g[1]
                    d[a][2] += value * g[2]
            trace = lame * (d[0][0] + d[1][1] + d[2][2])
            sxx, syy, szz = (trace + 2 * shear * d[a][a] for a in range(3))
            sxy = shear * (d[0][1] + d[1][0])
            syz = shear * (d[1][2] + d[2][1])
            szx = shear * (d[2][0] + d[0][2])
            tensor = ((sxx, sxy, szx), (sxy, syy, syz), (szx, syz, szz))
            for c, g in zip(corner, gradient):
                for a in range(3):
                    row = tensor[a]
                    internal[3 * c + a] += volume * (row[0] * g[0] + row[1] * g[1] + row[2] * g[2])

            printed = next(output, "").split()
            require(len(printed) == 9 and printed[:2] == ["element", str(elements)],
                    "output element lines are missing or out of order")
            got = [number(v) for v in printed[2:]]
            mine = (sxx, syy, szz, sxy, syz, szx)
            require(all(map(math.isfinite, mine)), "the printed displacements overflow the stresses")
            exact = (SIGMA, 0, 0, 0, 0, 0, SIGMA)
            for value, own, wanted in zip(got, (*mine, von_mises(*mine)), exact):
                stress_exact = max(stress_exact, abs(value - wanted))
                stress_recomputed = max(stress_recomputed, abs(value - own))

            top = root(parent, corner[0])
            for c in corner:
                used[c] = 1
                parent[root(parent, c)] = top
            # Traction integral over the faces of this element lying on x=L (load)
            # or on x=0 (what the support has to give back).
            for plane, sign in ((side, 1.0), (0.0, -1.0)):
                on = [c for c in corner if xyz[3 * c] == plane]
                if len(on) == 3:
                    a, b, c = (xyz[3 * i:3 * i + 3] for i in on)
                    area = math.hypot(*cross([b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)])) / 2
                    for i in on:
                        integral[3 * i] += sign * SIGMA * area / 3
        elif f[0] == "fix":
            require(f[2] in ("x", "y", "z"), f"bad axis {f[2]!r}")
            dof = 3 * index(f[1], nodes, "node") + "xyz".index(f[2])
            require(number(f[3]) == 0.0, "a support imposes a non-zero displacement")
            require(not fixed[dof], "degree of freedom fixed twice")
            fixed[dof] = 1
        else:
            require(f[2] in ("x", "y", "z"), f"bad axis {f[2]!r}")
            load[3 * index(f[1], nodes, "node") + "xyz".index(f[2])] += number(f[3])
    volumes += math.fsum(part)

    require(elements > 0 and seen_nodes == nodes, "model and output disagree on the size")
    require(next(output, None) is None, "output has extra lines")
    require(all(used), "a node belongs to no element")
    top = root(parent, 0)
    require(all(root(parent, i) == top for i in range(nodes)), "the mesh is not connected")
    require(all(fixed[3 * i + a] == (xyz[3 * i + a] == 0.0) for i in range(nodes) for a in range(3)),
            "supports are not the three symmetry planes")
    dofs = 3 * nodes
    free = dofs - sum(fixed)
    require((header["nodes"], header["elements"], header["dofs"], header["total"], header["free"])
            == (nodes, elements, dofs, dofs, free), "solver counts differ from the model")

    largest_load = max(map(abs, load))
    require(largest_load > 0, "the load is zero")
    young, nu = material
    strain = SIGMA / young
    factor = (strain, -nu * strain, -nu * strain)
    exact_top = strain * side
    residual2 = load2 = error2 = exact2 = 0.0
    error_max = reaction_recomputed = reaction_exact = load_error = 0.0
    force, moment = [0.0] * 3, [0.0] * 3
    for i in range(nodes):
        total = [0.0] * 3
        for a in range(3):
            k = 3 * i + a
            out_of_balance = internal[k] - load[k]
            load_error = max(load_error, abs(load[k] - (integral[k] if xyz[3 * i] == side else 0.0)))
            reaction_recomputed = max(reaction_recomputed, abs(reaction[k] - out_of_balance))
            exact = factor[a] * xyz[k]
            error_max = max(error_max, abs(u[k] - exact))
            error2 += (u[k] - exact) ** 2
            exact2 += exact ** 2
            if fixed[k]:
                require(u[k] == 0.0, "a fixed degree of freedom moved")
                wanted = integral[k] if a == 0 else 0.0
                reaction_exact = max(reaction_exact, abs(reaction[k] - wanted))
                total[a] = load[k] + reaction[k]
            else:
                residual2 += out_of_balance ** 2
                load2 += load[k] ** 2
                total[a] = load[k]
        for a in range(3):
            force[a] += total[a]
        arm = cross(xyz[3 * i:3 * i + 3], total)
        for a in range(3):
            moment[a] += arm[a]
    require(load2 > 0, "no load on a free degree of freedom")
    # With a load, a conjugate gradient started at zero cannot need no iteration.
    require(header["iterations"] > 0 or not header["solver"].startswith("cg "), "the solver declares no iteration")
    figures = {
        "free_residual": math.sqrt(residual2 / load2),
        "displacement_max": error_max / exact_top,
        "stress_exact": stress_exact / SIGMA,
        "stress_recomputed": stress_recomputed / SIGMA,
        "reaction_recomputed": reaction_recomputed / largest_load,
        "reaction_exact": reaction_exact / largest_load,
        "force_balance": math.hypot(*force) / (SIGMA * side ** 2),
        "moment_balance": math.hypot(*moment) / (SIGMA * side ** 3),
        "volume": abs(volumes - side ** 3) / side ** 3,
        "load": load_error / largest_load,
    }
    for name, value in figures.items():
        require(math.isfinite(value) and value <= LIMITS[name], f"{name} = {value:.3e} is above {LIMITS[name]:.0e}")
    declared, mine = header["declared_residual"], figures["free_residual"]
    require(abs(declared - mine) <= 0.01 * mine + 1e-12,
            f"declared residual {declared:.3e} differs from the recomputed {mine:.3e}")
    scales = [SIGMA * side ** 2] * 3 + [SIGMA * side ** 3] * 3
    for name, printed, mine, scale in zip(RESULTANTS, header["resultants"], force + moment, scales):
        limit = LIMITS["force_balance" if scale == scales[0] else "moment_balance"] * scale
        require(abs(printed) <= limit and abs(printed - mine) <= limit, f"declared {name} = {printed:.3e} is wrong")

    return {
        "nodes": nodes, "elements": elements, "dofs": dofs, "free_dofs": free,
        "solver": header["solver"],
        "declared_residual": header["declared_residual"],
        "applied_force_x_N": math.fsum(load[0::3]),
        "support_reaction_x_N": math.fsum(reaction[3 * i] for i in range(nodes) if fixed[3 * i]),
        "displacement_l2": math.sqrt(error2 / exact2),
        **figures,
    }


def main(argv):
    if len(argv) == 4 and argv[1] == "generate" and argv[2].isdigit() and int(argv[2]) > 0:
        generate(int(argv[2]), argv[3])
        return 0
    if len(argv) == 4 and argv[1] == "verify":
        try:
            print(json.dumps(verify(argv[2], argv[3])))
        except (Rejected, ValueError, IndexError, OSError) as error:
            print(f"rejected: {error}", file=sys.stderr)
            return 1
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
