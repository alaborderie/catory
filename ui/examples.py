"""Real Catory example definitions exposed by the local HTTP API.

The geometry, material parameters and load ranges are fixed here; every
example value returned by the API comes from an actual `catory` solve of the
Blood `plane` solver. Coordinates are exported in millimetres, displacements
in micrometres, forces in newtons and damage is dimensionless.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_PYTHON = str(_REPO / "python")
if _PYTHON not in sys.path:
    sys.path.insert(0, _PYTHON)

import catory  # noqa: E402

# Fractions of the requested load solved for each example. The same ramp is
# used for the elastic and the damaging example.
STEPS = (0.25, 0.5, 0.75, 1.0)

# Elastic strip: uniaxial tension of a 1 m x 0.2 m, 10 mm thick steel strip.
# E = 210 GPa, nu = 0.3. Axial stiffness E A / L = 420 MN/m, so 100 um of
# prescribed end displacement gives 42 kN.
ELASTIC_ID = "elastic-strip"
ELASTIC = {
    "id": ELASTIC_ID,
    "title": "Bande élastique en traction",
    "description": (
        "Bande d'acier 1000 x 200 mm, épaisseur 10 mm, E = 210 GPa, "
        "nu = 0,3, en contraintes planes (σzz = 0). Déplacement ux imposé sur le "
        "bord droit (xmax) ; bord gauche (xmin) : ux = 0 ; nœud 0 (coin "
        "inférieur gauche) : uy = 0. Solution linéaire élastique réelle."
    ),
    "load_um": 100.0,
    "min_um": 10.0,
    "max_um": 500.0,
}
ELASTIC_YOUNG = 210e9
ELASTIC_POISSON = 0.3
ELASTIC_THICKNESS = 0.01
ELASTIC_LENGTH = 1.0
ELASTIC_HEIGHT = 0.2
ELASTIC_NX = 4
ELASTIC_NY = 1

# Damage strip: AT2 phase-field strip derived from python/examples/at2_strip.py
# (E = 1000 Pa, nu = 0.3, thickness 0.1 m, Gc = 1e-5 J/m2, length = 0.1 m,
# eta = 1e-4), loaded to 300 um at the right edge. Damage increases over the
# load fractions and the reaction force peaks then softens.
DAMAGE_ID = "at2-strip"
DAMAGE = {
    "id": DAMAGE_ID,
    "title": "Bande AT2 avec endommagement progressif",
    "description": (
        "Bande 1000 x 200 mm en champ de phase AT2 (Gc = 1e-5 J/m², "
        "longueur interne 100 mm, eta = 1e-4), E = 1000 Pa, épaisseur 100 mm, "
        "en contraintes planes (σzz = 0). Déplacement ux imposé sur le bord "
        "droit (xmax) ; bord gauche (xmin) : ux = 0 ; nœud 0 (coin inférieur "
        "gauche) : uy = 0. L'endommagement nodal évolue ; à charge suffisante "
        "la force culmine puis adoucit, sans pic garanti à faible course."
    ),
    "load_um": 300.0,
    "min_um": 20.0,
    "max_um": 300.0,
}
DAMAGE_YOUNG = 1000.0
DAMAGE_POISSON = 0.3
DAMAGE_THICKNESS = 0.1
DAMAGE_LENGTH = 1.0
DAMAGE_HEIGHT = 0.2
DAMAGE_NX = 2
DAMAGE_NY = 2
DAMAGE_LAW = (1e-5, 0.1, 1e-4)  # (Gc J/m2, internal length m, residual eta)

_DEFINITIONS = {ELASTIC_ID: ELASTIC, DAMAGE_ID: DAMAGE}


def mesh_for(example_id):
    """Meshes for an example, in metres, rebuilt so models stay independent."""
    if example_id == ELASTIC_ID:
        return catory.rectangle(
            ELASTIC_LENGTH, ELASTIC_HEIGHT, ELASTIC_NX, ELASTIC_NY)
    if example_id == DAMAGE_ID:
        return catory.rectangle(
            DAMAGE_LENGTH, DAMAGE_HEIGHT, DAMAGE_NX, DAMAGE_NY)
    raise KeyError(example_id)


def geometry(example_id):
    """Return `(nodes_mm, cells)` with 0-based node indices and mm coordinates."""
    mesh = mesh_for(example_id)
    nodes_mm = [[x * 1000.0, y * 1000.0] for x, y in mesh.points]
    cells = [list(cell) for cell in mesh.cells]
    return mesh, nodes_mm, cells


def public_examples():
    """API payload for GET /api/examples, in deterministic order."""
    examples = []
    for definition in (ELASTIC, DAMAGE):
        _mesh, nodes_mm, cells = geometry(definition["id"])
        entry = dict(definition)
        entry["nodes"] = nodes_mm
        entry["cells"] = cells
        examples.append(entry)
    return {"examples": examples}


def definition(example_id):
    definition = _DEFINITIONS.get(example_id)
    if definition is None:
        raise KeyError(example_id)
    return definition


def check_load(example_id, load_um):
    """Return `load_um` as float if finite and inside the example range."""
    spec = definition(example_id)
    # `load_um` is already validated as a finite float by the server.
    if not (spec["min_um"] <= load_um <= spec["max_um"]):
        raise ValueError(
            f"load_um doit être compris entre {spec['min_um']:g} et "
            f"{spec['max_um']:g} um pour {example_id}")
    return float(load_um)


def driven_nodes(mesh):
    """Node indices of the loaded right edge (xmax group)."""
    return mesh.nodes("xmax")


def solve_elastic(load_um, *, binary=None, timeout=60.0):
    """Solve each ramp step of the elastic strip with a real Catory model."""
    frames = []
    for fraction in STEPS:
        level = load_um * fraction
        mesh = mesh_for(ELASTIC_ID)
        model = catory.PlaneModel(
            mesh, ELASTIC_YOUNG, ELASTIC_POISSON, ELASTIC_THICKNESS)
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=level * 1e-6)
        result = model.solve(binary=binary, timeout=timeout)
        driven = driven_nodes(mesh)
        force = abs(sum(result.reaction[node][0] for node in driven))
        frames.append({
            "displacement_um": level,
            "force_n": force,
            "u_um": [[ux * 1e6, uy * 1e6]
                     for ux, uy in result.displacement],
            "damage": None,
        })
    return {"frames": frames}


def solve_damage(load_um, *, binary=None, timeout=60.0):
    """Solve the AT2 strip once; every fraction yields real nodal fields."""
    mesh = mesh_for(DAMAGE_ID)
    model = catory.PlaneModel(
        mesh, DAMAGE_YOUNG, DAMAGE_POISSON, DAMAGE_THICKNESS,
        at2=DAMAGE_LAW, fractions=STEPS)
    model.fix("xmin", ux=0.0)
    model.fix(0, uy=0.0)
    model.fix("xmax", ux=load_um * 1e-6)
    result = model.solve(binary=binary, timeout=timeout)
    if len(result.fraction_history) != len(STEPS):
        raise catory.OutputError(
            "AT2 result does not contain one record per load fraction")
    driven = set(driven_nodes(mesh))
    node_count = len(mesh.points)
    frames = []
    for fraction, record in zip(STEPS, result.fraction_history):
        nodes = {node.node: node for node in record.nodes}
        if set(nodes) != set(range(node_count)):
            raise catory.OutputError(
                "AT2 fraction record does not cover every mesh node")
        ordered = [nodes[index] for index in range(node_count)]
        force = abs(sum(ordered[index].rx_N for index in driven))
        frames.append({
            "displacement_um": load_um * fraction,
            "force_n": force,
            "u_um": [[node.ux_m * 1e6, node.uy_m * 1e6] for node in ordered],
            "damage": [node.damage for node in ordered],
        })
    return {"frames": frames}


def solve_example(example_id, load_um, *, binary=None, timeout=60.0):
    """Run the real solver for `example_id` at a validated `load_um`."""
    if example_id == ELASTIC_ID:
        return solve_elastic(load_um, binary=binary, timeout=timeout)
    if example_id == DAMAGE_ID:
        return solve_damage(load_um, binary=binary, timeout=timeout)
    raise KeyError(example_id)
