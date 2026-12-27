"""Structured simplex meshes of a box and the model files of the three solvers,
shared by the direct solver tests and benchmark. Node indices count from 0."""

import itertools
import math
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINARIES = {name: ROOT / name / "build" / name for name in ("plane", "solid", "thermal")}


def box(cells, sides):
    """Nodes and simplices of a box: two triangles per cell in 2D, the six
    tetrahedra around one diagonal per cell in 3D."""
    dim = len(cells)
    counts = [c + 1 for c in cells]
    grid = [p[::-1] for p in itertools.product(*(range(n) for n in counts[::-1]))]
    index = {p: i for i, p in enumerate(grid)}
    nodes = [tuple(sides[a] * p[a] / cells[a] for a in range(dim)) for p in grid]
    elements = []
    for cell in itertools.product(*(range(c) for c in cells)):
        for axes in itertools.permutations(range(dim)):
            corner = list(cell)
            simplex = [index[tuple(corner)]]
            for axis in axes:
                corner[axis] += 1
                simplex.append(index[tuple(corner)])
            elements.append(simplex)
    return nodes, elements


def traction(nodes, elements, length, total):
    """Nodal values of a uniform load of resultant `total` on the face x = length."""
    shares = {}
    for element in elements:
        face = [n for n in element if nodes[n][0] == length]
        dim = len(nodes[0])
        if len(face) != dim:
            continue
        a = [nodes[face[1]][i] - nodes[face[0]][i] for i in range(dim)]
        if dim == 2:
            size = math.hypot(*a)
        else:
            b = [nodes[face[2]][i] - nodes[face[0]][i] for i in range(3)]
            size = math.hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                              a[0] * b[1] - a[1] * b[0]) / 2
        for n in face:
            shares[n] = shares.get(n, 0.0) + size / dim
    area = sum(shares.values())
    return {n: total * s / area for n, s in shares.items()}


def mechanical(nodes, elements, fixes, forces, e=210e9, nu=0.3, thickness=0.01):
    """`fixes` and `forces` are {(node, axis): value}."""
    dim = len(nodes[0])
    lines = ([f"thickness {thickness!r}"] if dim == 2 else []) + [f"material {e!r} {nu!r}"]
    lines += [f"node {i + 1} " + " ".join(map(repr, p)) for i, p in enumerate(nodes)]
    lines += [f"element {i + 1} " + " ".join(str(n + 1) for n in s) for i, s in enumerate(elements)]
    lines += [f"fix {n + 1} {'xyz'[a]} {v!r}" for (n, a), v in fixes.items()]
    lines += [f"force {n + 1} {'xyz'[a]} {v!r}" for (n, a), v in forces.items()]
    return "\n".join(lines) + "\n"


def thermal(nodes, elements, temperatures, sources=0.0, k=15.0, thickness=0.01):
    dim = len(nodes[0])
    lines = [f"dimension {dim}", f"conductivity {k!r}"]
    if dim == 2:
        lines.append(f"thickness {thickness!r}")
    lines += [f"node {i + 1} " + " ".join(map(repr, p)) for i, p in enumerate(nodes)]
    lines += [f"element {i + 1} " + " ".join(str(n + 1) for n in s) for i, s in enumerate(elements)]
    lines += [f"temperature {n + 1} {t!r}" for n, t in temperatures.items()]
    if sources:
        lines += [f"source {i + 1} {sources!r}" for i in range(len(elements))]
    return "\n".join(lines) + "\n"


def cantilever(cells, sides, e=210e9):
    """Mechanical model clamped on x = 0, loaded downward on the other end."""
    nodes, elements = box(cells, sides)
    dim = len(cells)
    fixes = {(i, a): 0.0 for i, p in enumerate(nodes) if p[0] == 0 for a in range(dim)}
    forces = {(n, 1): f for n, f in traction(nodes, elements, sides[0], -1000.0).items()}
    return mechanical(nodes, elements, fixes, forces, e=e)


def heated(cells, sides):
    """Thermal model held on x = 0 and heated by a uniform source."""
    nodes, elements = box(cells, sides)
    return thermal(nodes, elements, {i: 20.0 for i, p in enumerate(nodes) if p[0] == 0}, sources=1e6)


def run(solver, text, *flags, env=None):
    """`env` adds to the environment."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        return subprocess.run([str(BINARIES[solver]), *flags, str(path)],
                              capture_output=True, text=True, timeout=600,
                              env={**os.environ, **(env or {})})


def parse(output):
    """Node value rows and the fields of the `# solver` line."""
    rows, solver = [], {}
    for line in output.splitlines():
        fields = line.split()
        if fields[0] == "node":
            rows.append([float(v) for v in fields[2:]])
        elif fields[:2] == ["#", "solver"]:
            solver["method"] = fields[2]
            solver.update({fields[i]: float(fields[i + 1]) for i in range(4, len(fields), 2)})
    return rows, solver


def primary(solver, rows, dim):
    """Displacements or temperatures, one flat list."""
    last = dim + 1 if solver == "thermal" else 2 * dim
    return [v for row in rows for v in row[dim:last]]


def difference(a, b):
    """Largest difference, relative to the largest value."""
    return max(abs(x - y) for x, y in zip(a, b)) / max(map(abs, a))
