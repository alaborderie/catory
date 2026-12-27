"""Comparison cases: model data, solver input text and closed-form fields. SI units.

Nothing here imports the Catory Python package: meshes, loads and model files are
written independently of it. Node and element indices count from 0.
"""

import math
from dataclasses import dataclass, field

AXES = "xyz"


@dataclass
class Model:
    solver: str  # plane, solid or thermal
    dim: int
    nodes: list  # coordinate tuples, m
    elements: list  # node index tuples
    params: dict
    fixes: dict = field(default_factory=dict)  # (node, component) -> value
    loads: dict = field(default_factory=dict)  # (node, component) -> N or W
    sources: dict = field(default_factory=dict)  # element -> W/m3
    fluxes: list = field(default_factory=list)  # (facet nodes, W/m2 into the body)

    def add_load(self, node, component, value):
        key = (node, component)
        self.loads[key] = self.loads.get(key, 0.0) + value

    def to_text(self):
        p = self.params
        out = []
        if self.solver == "thermal":
            out += [f"dimension {self.dim}", f"conductivity {p['k']!r}"]
        else:
            out.append(f"material {p['E']!r} {p['nu']!r}")
        if "thickness" in p:
            out.append(f"thickness {p['thickness']!r}")
        for i, x in enumerate(self.nodes):
            out.append(f"node {i + 1} " + " ".join(repr(c) for c in x))
        for i, e in enumerate(self.elements):
            out.append(f"element {i + 1} " + " ".join(str(n + 1) for n in e))
        for (n, c), v in sorted(self.fixes.items()):
            if self.solver == "thermal":
                out.append(f"temperature {n + 1} {v!r}")
            else:
                out.append(f"fix {n + 1} {AXES[c]} {v!r}")
        for (n, c), v in sorted(self.loads.items()):
            out.append(f"force {n + 1} {AXES[c]} {v!r}")
        for e, v in sorted(self.sources.items()):
            out.append(f"source {e + 1} {v!r}")
        for facet, q in self.fluxes:
            out.append("flux " + " ".join(str(n + 1) for n in facet) + f" {q!r}")
        return "\n".join(out) + "\n"


@dataclass
class Case:
    name: str
    title: str
    levels: list
    build: object  # level -> Model
    primary: object  # coordinates -> tuple (displacement in m, or temperature)
    secondary: object  # coordinates -> tuple (stress in Pa, or flux in W/m2)
    units: tuple  # (primary, secondary, reaction)
    h: object  # level -> characteristic size, m
    heat_in: float = None  # exact heat entering through one prescribed boundary, W
    heat_nodes: object = None  # coordinates -> True on that boundary


def quad_grid(n1, n2, point):
    """Nodes of an (n1+1) x (n2+1) grid and its triangles, counter-clockwise."""
    nodes = [point(i, j) for j in range(n2 + 1) for i in range(n1 + 1)]
    tris = []
    for j in range(n2):
        for i in range(n1):
            a = j * (n1 + 1) + i
            b, c, d = a + 1, a + n1 + 2, a + n1 + 1
            tris += [(a, b, c), (a, c, d)]
    return nodes, tris


KUHN = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def box_grid(n, origin, size):
    """Structured box cut into six tetrahedra per cell (Kuhn)."""
    nx, ny, nz = n

    def index(i, j, k):
        return (k * (ny + 1) + j) * (nx + 1) + i

    nodes = [
        tuple(origin[a] + size[a] * t / n[a] for a, t in enumerate((i, j, k)))
        for k in range(nz + 1)
        for j in range(ny + 1)
        for i in range(nx + 1)
    ]
    tets = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                for order in KUHN:
                    corner = [i, j, k]
                    tet = [index(*corner)]
                    for axis in order:
                        corner[axis] += 1
                        tet.append(index(*corner))
                    tets.append(tuple(tet))
    return nodes, tets


# Thick cylinder under internal pressure, plane stress (Lame), quarter model.
LAME = dict(a=0.1, b=0.2, p=100e6, E=210e9, nu=0.3, thickness=0.01)


def polar(a, b, nr, nt):
    def point(i, j):
        r = a + (b - a) * i / nr
        if j == 0:
            return (r, 0.0)
        if j == nt:
            return (0.0, r)
        t = 0.5 * math.pi * j / nt
        return (r * math.cos(t), r * math.sin(t))

    return quad_grid(nr, nt, point)


def lame_model(nr):
    c = LAME
    nt = 2 * nr
    nodes, elements = polar(c["a"], c["b"], nr, nt)
    m = Model("plane", 2, nodes, elements, {k: c[k] for k in ("E", "nu", "thickness")})
    row = nr + 1
    for i in range(row):
        m.fixes[(i, 1)] = 0.0
        m.fixes[(nt * row + i, 0)] = 0.0
    for j in range(nt):
        n1, n2 = j * row, (j + 1) * row
        dx = nodes[n2][0] - nodes[n1][0]
        dy = nodes[n2][1] - nodes[n1][1]
        # pressure on the chord: (dy, -dx) points away from the centre
        for n in (n1, n2):
            m.add_load(n, 0, 0.5 * c["p"] * c["thickness"] * dy)
            m.add_load(n, 1, -0.5 * c["p"] * c["thickness"] * dx)
    return m


def lame_displacement(x):
    c = LAME
    r = math.hypot(*x)
    a2, b2 = c["a"] ** 2, c["b"] ** 2
    ur = c["p"] * a2 / (c["E"] * (b2 - a2)) * ((1 - c["nu"]) * r + (1 + c["nu"]) * b2 / r)
    return (ur * x[0] / r, ur * x[1] / r)


def lame_stress(x):
    c = LAME
    r = math.hypot(*x)
    a2, b2 = c["a"] ** 2, c["b"] ** 2
    A = c["p"] * a2 / (b2 - a2)
    sr, st = A * (1 - b2 / r**2), A * (1 + b2 / r**2)
    co, si = x[0] / r, x[1] / r
    return (sr * co * co + st * si * si, sr * si * si + st * co * co, (sr - st) * si * co)


# Pure bending of a rectangular prism: sxx = E k y, all other stresses zero.
BEND = dict(L=1.0, H=0.5, B=0.5, E=210e9, nu=0.3, smax=100e6)
BEND["k"] = BEND["smax"] / (BEND["E"] * BEND["H"] / 2)


def bending_model(m_cells):
    c = BEND
    n = (2 * m_cells, m_cells, m_cells)
    nodes, elements = box_grid(n, (0.0, -c["H"] / 2, -c["B"] / 2), (c["L"], c["H"], c["B"]))
    model = Model("solid", 3, nodes, elements, {"E": c["E"], "nu": c["nu"]})
    for end, sign in ((0.0, -1.0), (c["L"], 1.0)):
        faces = {}
        for e in elements:
            on = tuple(sorted(v for v in e if nodes[v][0] == end))
            if len(on) == 3:
                faces[on] = True
        for f in faces:
            p, q, r = (nodes[v] for v in f)
            area = 0.5 * abs((q[1] - p[1]) * (r[2] - p[2]) - (r[1] - p[1]) * (q[2] - p[2]))
            t = [sign * c["E"] * c["k"] * nodes[v][1] for v in f]
            for v, ti in zip(f, t):
                # exact integral of a linear traction against a linear shape function
                model.add_load(v, 0, area / 12 * (ti + sum(t)))

    def at(y, z):
        return nodes.index((0.0, y, z))

    for node, components in ((at(0, 0), (0, 1, 2)), (at(c["H"] / 2, 0), (0, 2)), (at(0, c["B"] / 2), (0,))):
        for comp in components:
            model.fixes[(node, comp)] = 0.0
    return model


def bending_displacement(x):
    k, nu = BEND["k"], BEND["nu"]
    X, y, z = x
    return (k * X * y, -k * (X * X + nu * (y * y - z * z)) / 2, -nu * k * y * z)


def bending_stress(x):
    return (BEND["E"] * BEND["k"] * x[1], 0.0, 0.0, 0.0, 0.0, 0.0)


# Radial conduction in an annulus, quarter model, both radii at fixed temperature.
RING = dict(a=0.1, b=0.2, k=15.0, Ta=100.0, Tb=20.0, thickness=0.01)


def ring_model(nr):
    c = RING
    nt = 2 * nr
    nodes, elements = polar(c["a"], c["b"], nr, nt)
    m = Model("thermal", 2, nodes, elements, {"k": c["k"], "thickness": c["thickness"]})
    row = nr + 1
    for j in range(nt + 1):
        m.fixes[(j * row, 0)] = c["Ta"]
        m.fixes[(j * row + nr, 0)] = c["Tb"]
    return m


def ring_temperature(x):
    c = RING
    r = math.hypot(*x)
    return (c["Ta"] + (c["Tb"] - c["Ta"]) * math.log(r / c["a"]) / math.log(c["b"] / c["a"]),)


def ring_flux(x):
    c = RING
    r2 = x[0] ** 2 + x[1] ** 2
    s = c["k"] * (c["Ta"] - c["Tb"]) / math.log(c["b"] / c["a"]) / r2
    return (s * x[0], s * x[1])


# Slab with uniform source, fixed temperature at x = 0, entering flux at x = L.
SLAB = dict(L=0.1, H=0.05, B=0.05, k=15.0, T0=20.0, Q=1e6, q=5e4)


def slab_model(m_cells):
    c = SLAB
    n = (2 * m_cells, m_cells, m_cells)
    nodes, elements = box_grid(n, (0.0, 0.0, 0.0), (c["L"], c["H"], c["B"]))
    m = Model("thermal", 3, nodes, elements, {"k": c["k"]})
    for i, x in enumerate(nodes):
        if x[0] == 0.0:
            m.fixes[(i, 0)] = c["T0"]
    m.sources = {e: c["Q"] for e in range(len(elements))}
    faces = {}
    for e in elements:
        on = tuple(sorted(v for v in e if nodes[v][0] == c["L"]))
        if len(on) == 3:
            faces[on] = True
    m.fluxes = [(f, c["q"]) for f in faces]
    return m


def slab_temperature(x):
    c = SLAB
    return (c["T0"] + (c["q"] + c["Q"] * c["L"]) * x[0] / c["k"] - c["Q"] * x[0] ** 2 / (2 * c["k"]),)


def slab_flux(x):
    c = SLAB
    return (-(c["q"] + c["Q"] * (c["L"] - x[0])), 0.0, 0.0)


CASES = {
    case.name: case
    for case in (
        Case("lame_plane", "Thick cylinder under internal pressure, plane stress, T3",
             [8, 16, 32], lame_model, lame_displacement, lame_stress, ("m", "Pa", "N"),
             lambda n: (LAME["b"] - LAME["a"]) / n),
        Case("bending_solid", "Pure bending of a prism, 3D elasticity, T4",
             [2, 4, 8, 10], bending_model, bending_displacement, bending_stress, ("m", "Pa", "N"),
             lambda n: BEND["H"] / n),
        Case("annulus_thermal2d", "Radial conduction in an annulus, T3",
             [8, 16, 32], ring_model, ring_temperature, ring_flux, ("degC", "W/m2", "W"),
             lambda n: (RING["b"] - RING["a"]) / n,
             heat_in=RING["k"] * RING["thickness"] * (RING["Ta"] - RING["Tb"])
             * math.pi / 2 / math.log(RING["b"] / RING["a"]),
             heat_nodes=lambda x: math.isclose(math.hypot(*x), RING["a"])),
        Case("slab_thermal3d", "Slab with source and entering flux, T4",
             [2, 4, 8], slab_model, slab_temperature, slab_flux, ("degC", "W/m2", "W"),
             lambda n: SLAB["H"] / n,
             heat_in=-(SLAB["Q"] * SLAB["L"] + SLAB["q"]) * SLAB["H"] * SLAB["B"],
             heat_nodes=lambda x: x[0] == 0.0),
    )
}
