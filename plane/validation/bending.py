#!/usr/bin/env python3
"""Convergence of the plane-stress T3 solver on pure bending, standard library only.

The solver is run as a black box: this file writes its model file and reads its
output. The derivation is in ../README.md.

    python3 validation/bending.py                       # default ladder, JSON on stdout
    python3 validation/bending.py --ny 512 --repeat 1   # 1,051,650 dofs
    python3 validation/bending.py --write model.txt --ny 512   # model only
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = ROOT.parent
# Every Blood file that goes into build/plane: the workspace, the plane package
# and the fem engine it depends on.
SOURCES = ("workspace.blood", "fem/*.blood", "plane/src/*.blood")

LENGTH, HEIGHT, THICKNESS = 2.0, 1.0, 0.01  # m
YOUNG, POISSON = 210e9, 0.3  # Pa, -
SIGMA_MAX = 100e6  # Pa, at y = +H/2
K = SIGMA_MAX / (YOUNG * HEIGHT / 2)  # 1/m, sigma_xx = E K y
MOMENT = THICKNESS * YOUNG * K * HEIGHT ** 3 / 12  # N m
ENERGY = MOMENT * K * LENGTH / 2  # J

# Accepted observed orders between the two finest meshes (theory: 2 and 1).
ORDER_U = (1.8, 2.2)
ORDER_SIGMA = (0.9, 1.1)
MAX_RESIDUAL = 1e-8


def exact_u(x, y):
    return K * x * y, -K * (x * x + POISSON * y * y) / 2


def exact_stress(x, y):
    return YOUNG * K * y, 0.0, 0.0


# Dunavant's 6-point rule, exact for degree 4: the displacement error is a
# quadratic per triangle, so its square is integrated without quadrature error.
def _orbit(a, w):
    b = 1 - 2 * a
    return [((b, a, a), w), ((a, b, a), w), ((a, a, b), w)]


QUADRATURE = (_orbit(0.445948490915965, 0.223381589678011)
              + _orbit(0.091576213509771, 0.109951743655322))


def check_ny(ny):
    if ny < 2 or ny % 2:
        raise ValueError("ny must be even and at least 2 (a node is needed at y = 0)")


def counts(ny):
    check_ny(ny)
    nx = int(LENGTH / HEIGHT) * ny
    nodes = (nx + 1) * (ny + 1)
    return {"nx": nx, "ny": ny, "nodes": nodes, "elements": 2 * nx * ny, "dofs": 2 * nodes}


class Mesh:
    """Rectangle [0, L] x [-H/2, H/2], square cells cut along one diagonal."""

    def __init__(self, ny):
        c = counts(ny)
        self.ny, self.nx = ny, c["nx"]
        nx = self.nx
        self.nodes = [(LENGTH * i / nx, HEIGHT * (j / ny - 0.5))
                      for j in range(ny + 1) for i in range(nx + 1)]
        self.elements = []
        for j in range(ny):
            for i in range(nx):
                a = j * (nx + 1) + i
                b, c_, d = a + 1, a + nx + 2, a + nx + 1
                self.elements += [(a, b, c_), (a, c_, d)]
        self.h = HEIGHT / ny

    def node(self, i, j):
        return j * (self.nx + 1) + i


def supports(mesh):
    """Three dofs that remove the rigid motions, at the exact values (all zero):
    u and v at (0, 0), u at (0, H/2)."""
    middle = mesh.node(0, mesh.ny // 2)
    top = mesh.node(0, mesh.ny)
    return {(middle, 0): 0.0, (middle, 1): 0.0, (top, 0): 0.0}


def loads(mesh):
    """Consistent nodal forces of the linear traction on x = 0 and x = L,
    integrated in closed form. Top and bottom are traction free."""
    forces = {}
    for i, normal in ((0, -1.0), (mesh.nx, 1.0)):
        for j in range(mesh.ny):
            a, b = mesh.node(i, j), mesh.node(i, j + 1)
            ya, yb = mesh.nodes[a][1], mesh.nodes[b][1]
            factor = normal * THICKNESS * YOUNG * K * (yb - ya) / 6
            forces[a] = forces.get(a, 0.0) + factor * (2 * ya + yb)
            forces[b] = forces.get(b, 0.0) + factor * (ya + 2 * yb)
    return {(node, 0): value for node, value in forces.items()}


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


def number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite number in the solver output: {text}")
    return value


# Every comment line the solver prints: I is an unsigned integer, X a finite number.
COMMENTS = {name: shape.split() for name, shape in (
    ("title", "# catory plane: nodes I elements I dofs I"),
    ("dofs", "# dofs total I free I"),
    ("solver", "# solver cg jacobi iterations I relative_residual X"),
    ("equilibrium", "# equilibrium sum_fx_N X sum_fy_N X sum_mz_Nm X"),
    ("node", "# node id x_m y_m ux_m uy_m rx_N ry_N"),
    ("element", "# element id sxx_Pa syy_Pa sxy_Pa von_mises_Pa"))}
ROW_FIELDS = {"node": 8, "element": 6}


def comment(fields):
    """-> (name, values) of a comment line that has one of the known shapes."""
    for name, shape in COMMENTS.items():
        if len(fields) == len(shape) and all(
                w == s or s == "X" or (s == "I" and w.isascii() and w.isdigit())
                for w, s in zip(fields, shape)):
            return name, [number(w) for w, s in zip(fields, shape) if s in ("I", "X")]
    raise ValueError(f"malformed line in the solver output: {' '.join(fields)!r}")


def read_output(lines):
    """-> u (flat), reactions (flat), element stresses, solver diagnostics.
    Node and element ids must each run 1, 2, ..., n in order (evaluate checks n
    against the mesh), every line must be well formed and every number the
    solver prints must be finite, used here or not."""
    u, reaction, stress, solver = [], [], [], {}
    seen = {"node": 0, "element": 0}
    for line in lines:
        f = line.split()
        kind = f[0] if f else ""
        if kind == "#":
            name, values = comment(f)
            if name == "dofs":
                solver.update(dofs_total=int(values[0]), dofs_free=int(values[1]))
            elif name == "solver":
                solver.update(iterations=int(values[0]), relative_residual=values[1])
            continue
        if len(f) != ROW_FIELDS.get(kind):
            raise ValueError(f"malformed line in the solver output: {line.rstrip()!r}")
        seen[kind] += 1
        # Text equality also rejects 1.0, 01, nan and inf.
        if f[1] != str(seen[kind]):
            raise ValueError(f"{kind} id {f[1]!r} in the solver output, expected {seen[kind]}")
        values = [number(v) for v in f[2:]]
        if kind == "node":
            _, _, ux, uy, rx, ry = values
            u += (ux, uy)
            reaction += (rx, ry)
        else:
            stress.append(tuple(values[:3]))
    return u, reaction, stress, solver


def evaluate(mesh, u, reaction, stress):
    """Errors, true residual and equilibrium of a candidate solution, computed
    here: nothing the solver reports about itself is used."""
    if len(u) != 2 * len(mesh.nodes) or len(reaction) != len(u) or len(stress) != len(mesh.elements):
        raise ValueError("solution does not match the mesh")
    # max() and comparisons can silently drop a NaN, so reject it on entry.
    if not all(map(math.isfinite, (*u, *reaction, *(v for s in stress for v in s)))):
        raise ValueError("non-finite number in the solution")
    c = YOUNG / (1 - POISSON ** 2)
    shear = YOUNG / (2 * (1 + POISSON))
    internal = [0.0] * len(u)
    error_u = norm_u = error_s = norm_s = mismatch = energy = 0.0
    # Rigid motions about (L/2, 0), orthogonal over the rectangle, and the
    # integrals of their squares.
    rigid = [0.0, 0.0, 0.0]
    area_total = LENGTH * HEIGHT
    rigid_squares = (area_total, area_total, area_total * (LENGTH ** 2 + HEIGHT ** 2) / 12)
    for tri, given in zip(mesh.elements, stress):
        (x1, y1), (x2, y2), (x3, y3) = (mesh.nodes[n] for n in tri)
        det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = det / 2
        grad = (((y2 - y3) / det, (x3 - x2) / det),
                ((y3 - y1) / det, (x1 - x3) / det),
                ((y1 - y2) / det, (x2 - x1) / det))
        ux = [u[2 * n] for n in tri]
        uy = [u[2 * n + 1] for n in tri]
        exx = sum(g[0] * v for g, v in zip(grad, ux))
        eyy = sum(g[1] * v for g, v in zip(grad, uy))
        gxy = sum(g[1] * a + g[0] * b for g, a, b in zip(grad, ux, uy))
        sxx = c * (exx + POISSON * eyy)
        syy = c * (eyy + POISSON * exx)
        sxy = shear * gxy
        for g, n in zip(grad, tri):
            internal[2 * n] += THICKNESS * area * (g[0] * sxx + g[1] * sxy)
            internal[2 * n + 1] += THICKNESS * area * (g[1] * syy + g[0] * sxy)
        energy += THICKNESS * area * (sxx * exx + syy * eyy + sxy * gxy) / 2
        mismatch = max(mismatch, abs(given[0] - sxx), abs(given[1] - syy), abs(given[2] - sxy))
        for (l1, l2, l3), weight in QUADRATURE:
            x = l1 * x1 + l2 * x2 + l3 * x3
            y = l1 * y1 + l2 * y2 + l3 * y3
            w = weight * area
            eu, ev = exact_u(x, y)
            du = l1 * ux[0] + l2 * ux[1] + l3 * ux[2] - eu
            dv = l1 * uy[0] + l2 * uy[1] + l3 * uy[2] - ev
            error_u += w * (du * du + dv * dv)
            norm_u += w * (eu * eu + ev * ev)
            rigid[0] += w * du
            rigid[1] += w * dv
            rigid[2] += w * ((x - LENGTH / 2) * dv - y * du)
            a, b, s = exact_stress(x, y)
            # Frobenius norm of the tensor, on the stresses the solver printed.
            error_s += w * ((given[0] - a) ** 2 + (given[1] - b) ** 2 + 2 * (given[2] - s) ** 2)
            norm_s += w * (a * a + b * b + 2 * s * s)

    applied = loads(mesh)
    fixed = supports(mesh)
    force = [0.0] * len(u)
    for (node, axis), value in applied.items():
        force[2 * node + axis] = value
    free = [2 * n + a for n in range(len(mesh.nodes)) for a in (0, 1) if (n, a) not in fixed]
    # Prescribed values are zero, so the free right-hand side is the free load.
    residual = math.hypot(*(internal[d] - force[d] for d in free)) / math.hypot(*(force[d] for d in free))
    held = {(n, a): internal[2 * n + a] - force[2 * n + a] for n, a in fixed}
    total = list(force)
    for (node, axis), value in held.items():
        total[2 * node + axis] += value
    traction = THICKNESS * SIGMA_MAX * HEIGHT / 4  # resultant of one half-edge, N
    return {
        # Checked on the given displacements: the rigid-motion projection below
        # would absorb a shifted solution.
        "prescribed_u_error_max_m": max(
            abs(u[2 * n + a] - value) for (n, a), value in fixed.items()),
        # L2 norms are integrals over the area, not RMS values: m * m and Pa * m.
        "l2_u_m2": math.sqrt(error_u),
        "l2_u_relative": math.sqrt(error_u / norm_u),
        # The error left once its best rigid motion is removed: what the three
        # point supports do not decide.
        "l2_u_strain_part_m2": math.sqrt(max(
            0.0, error_u - sum(v * v / n for v, n in zip(rigid, rigid_squares)))),
        "l2_stress_Pa_m": math.sqrt(error_s),
        "l2_stress_relative": math.sqrt(error_s / norm_s),
        "true_relative_residual": residual,
        "reaction_max_over_half_edge_force": max(abs(v) for v in held.values()) / traction,
        "reported_reaction_gap_over_half_edge_force":
            max(abs(reaction[2 * n + a] - held[n, a]) for n, a in fixed) / traction,
        "sum_fx_over_half_edge_force": abs(math.fsum(total[0::2])) / traction,
        "sum_fy_over_half_edge_force": abs(math.fsum(total[1::2])) / traction,
        "sum_mz_over_moment": abs(math.fsum(
            x * total[2 * n + 1] - y * total[2 * n] for n, (x, y) in enumerate(mesh.nodes))) / MOMENT,
        "stress_vs_displacement_max_over_sigma_max": mismatch / SIGMA_MAX,
        "strain_energy_J": energy,
        "strain_energy_over_exact": energy / ENERGY,
    }


def add_orders(levels):
    for coarse, fine in zip(levels, levels[1:]):
        ratio = math.log(coarse["h_m"] / fine["h_m"])
        for name, key in (("order_u", "l2_u_m2"), ("order_u_strain_part", "l2_u_strain_part_m2"),
                          ("order_stress", "l2_stress_Pa_m")):
            fine[name] = math.log(coarse[key] / fine[key]) / ratio


def verdict(levels):
    """Reasons to reject a refinement study; empty when it passes."""
    failures = []
    if len(levels) < 2:
        return ["fewer than two meshes: no observed order"]
    for level in levels:
        for key, value in level.items():
            if isinstance(value, float) and not math.isfinite(value):
                failures.append(f"ny={level['ny']}: {key} is not finite")
        # The solver copies prescribed values to its output, so equality is exact.
        if level["prescribed_u_error_max_m"] != 0.0:
            failures.append(f"ny={level['ny']}: prescribed_u_error_max_m = "
                            f"{level['prescribed_u_error_max_m']:.3e}")
        for key in ("true_relative_residual", "reaction_max_over_half_edge_force",
                    "reported_reaction_gap_over_half_edge_force", "sum_fx_over_half_edge_force",
                    "sum_fy_over_half_edge_force", "sum_mz_over_moment",
                    "stress_vs_displacement_max_over_sigma_max"):
            if not level[key] <= MAX_RESIDUAL:
                failures.append(f"ny={level['ny']}: {key} = {level[key]:.3e}")
        # A conforming Galerkin solution under exact loads stores less energy.
        if not level["strain_energy_over_exact"] <= 1 + MAX_RESIDUAL:
            failures.append(f"ny={level['ny']}: strain energy above the exact one")
    for name, (low, high) in (("order_u", ORDER_U), ("order_u_strain_part", ORDER_U),
                              ("order_stress", ORDER_SIGMA)):
        value = levels[-1][name]
        if not low <= value <= high:
            failures.append(f"{name} = {value:.3f}, expected {low} to {high}")
    return failures


def run_solver(binary, model, folder):
    """One process. GNU time gives the child's own peak memory: a rusage taken
    from this process would inherit Python's."""
    out, stats = folder / "out.txt", folder / "time.txt"
    command = ["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats), str(binary), str(model)]
    with open(out, "w") as stdout:
        done = subprocess.run(command, stdout=stdout, stderr=subprocess.PIPE, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"solver exit {done.returncode}: {done.stderr.strip()}")
    wall, user, system, rss = stats.read_text().split()
    return out, {"wall_s": float(wall), "cpu_s": round(float(user) + float(system), 2),
                 "peak_rss_MiB": round(int(rss) / 1024, 1)}


def measure(binary, ny, repeat):
    mesh = Mesh(ny)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        model = folder / "model.txt"
        with open(model, "w") as f:
            write_model(mesh, f)
        runs, digests = [], set()
        for _ in range(repeat):
            out, cost = run_solver(binary, model, folder)
            runs.append(cost)
            digests.add(hashlib.sha256(out.read_bytes()).hexdigest())
        with open(out) as f:
            u, reaction, stress, solver = read_output(f)
        level = {**counts(ny), "h_m": mesh.h, **evaluate(mesh, u, reaction, stress)}
        level["free_dofs"] = level["dofs"] - len(supports(mesh))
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


def first_line(command):
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout.splitlines()[0]
    except (OSError, IndexError):
        return "unknown"


def proc_field(path, name):
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(name):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def source_files():
    """Repository-relative paths of the solver sources."""
    files = []
    for pattern in SOURCES:
        found = sorted(p.relative_to(REPOSITORY).as_posix()
                       for p in REPOSITORY.glob(pattern) if p.is_file())  # not .blood/
        if not found:
            raise RuntimeError(f"no solver source matches {pattern}")
        files += found
    return files


def sources_sha256(replaced=None):
    """Over each path and content, in the order of source_files(). `replaced`
    gives other content for some paths."""
    digest = hashlib.sha256()
    for name in source_files():
        content = (replaced or {}).get(name)
        if content is None:
            content = (REPOSITORY / name).read_bytes()
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


THREAD_VARIABLES = ("CATORY_THREADS", "BLOOD_THREADS")
MAX_THREADS = 4096  # Catory limit and reporting bound for both variables


def requested_thread_environment(environ=None):
    """Thread settings requested by the environment, never the active count.

    Only the two known variables are exported. Absence is null, an accepted
    decimal is an integer, and any other text is reported as "invalid" without
    copying its content into the report. This is a reporting convention,
    not a validation of the Blood runtime's pool configuration.
    """
    environ = os.environ if environ is None else environ
    result = {}
    for name in THREAD_VARIABLES:
        text = environ.get(name)
        if text is None:
            result[name] = None
            continue
        match = re.fullmatch(r"[+]?0*([1-9][0-9]{0,3})", text)
        result[name] = (int(match[1]) if match and int(match[1]) <= MAX_THREADS
                        else "invalid")
    return result


def environment(binary):
    """Hardware and versions, with no host name, user name or path."""
    cores = set()
    try:
        package = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "physical id":
                package = value.strip()
            elif key.strip() == "core id":
                cores.add((package, value.strip()))
    except OSError:
        pass
    blood = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
    return {
        "cpu": proc_field("/proc/cpuinfo", "model name"),
        "physical_cores": len(cores) or None,
        "logical_cpus": os.cpu_count(),
        "memory_total": proc_field("/proc/meminfo", "MemTotal"),
        "kernel": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "blood": first_line([blood, "--version"]),
        "clang": first_line(["clang", "--version"]),
        "solver_sources": source_files(),
        "solver_sources_sha256": sources_sha256(),
        "solver_binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "requested_thread_environment": requested_thread_environment(os.environ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256],
                        help="cells across the height, even (nx = 2 ny)")
    parser.add_argument("--repeat", type=int, default=3, help="timed runs per mesh")
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "plane")
    parser.add_argument("--json", type=Path, help="also write the report to this file")
    parser.add_argument("--write", type=Path, help="write the model of the first --ny and stop")
    args = parser.parse_args()
    for ny in args.ny:
        check_ny(ny)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if sorted(set(args.ny)) != args.ny:
        parser.error("--ny must be strictly increasing")
    if args.write:
        with open(args.write, "w") as f:
            write_model(Mesh(args.ny[0]), f)
        print(json.dumps(counts(args.ny[0]), allow_nan=False), file=sys.stderr)
        return 0
    binary = args.binary.resolve()
    load_before = os.getloadavg()
    levels = []
    for ny in args.ny:
        levels.append(measure(binary, ny, args.repeat))
        add_orders(levels)
        last = levels[-1]
        print(f"ny={ny} dofs={last['dofs']} l2_u={last['l2_u_relative']:.3e} "
              f"l2_stress={last['l2_stress_relative']:.3e} wall={last['wall_s']['median']}s",
              file=sys.stderr, flush=True)
    failures = verdict(levels)
    report = {
        "case": {"name": "pure bending, plane stress, T3", "length_m": LENGTH, "height_m": HEIGHT,
                 "thickness_m": THICKNESS, "young_Pa": YOUNG, "poisson": POISSON,
                 "sigma_max_Pa": SIGMA_MAX, "curvature_per_m": K, "moment_Nm": MOMENT,
                 "exact_strain_energy_J": ENERGY},
        "environment": environment(binary),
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
