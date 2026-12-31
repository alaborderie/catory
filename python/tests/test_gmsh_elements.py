"""Tests for the higher-order ASCII Gmsh .msh reader."""

import dataclasses
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.gmsh_elements import GmshHigherOrderMesh  # noqa: E402

ELEMENT_DIM = {
    1: 1,
    2: 2,
    3: 2,
    4: 3,
    5: 3,
    8: 1,
    9: 2,
    11: 3,
    16: 2,
}

READERS = {
    "Q4": catory.read_gmsh_q4,
    "H8": catory.read_gmsh_h8,
    "T6": catory.read_gmsh_t6,
    "Q8": catory.read_gmsh_q8,
    "T10": catory.read_gmsh_t10,
}

MESH_CLASSES = {
    "Q4": catory.MeshQ4,
    "H8": catory.MeshH8,
    "T6": catory.MeshT6,
    "Q8": catory.MeshQ8,
    "T10": catory.MeshT10,
}


def q4_template():
    nodes = [
        (501, (0.0, 0.0, 0.0)),
        (233, (1.0, 1.0, 0.0)),
        (17, (1.0, 0.0, 0.0)),
        (88, (0.0, 1.0, 0.0)),
        (990, (5.0, 5.0, 0.0)),  # unused, must be compacted away
    ]
    cells = [(10, [501, 17, 233, 88])]
    boundaries = [
        (1, 1, [501, 88]),
        (1, 2, [17, 233]),
    ]
    return {
        "name": "Q4",
        "dim": 2,
        "cell_type": 3,
        "nodes": nodes,
        "cells": cells,
        "boundaries": boundaries,
        "names": [(1, 1, "left"), (1, 2, "right"), (2, 10, "plate")],
        "expected_cell_coords": [
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        ],
    }


def t6_template():
    nodes = [
        (700, (0.0, 0.0, 0.0)),       # A
        (15, (1.0, 0.0, 0.0)),        # B
        (404, (1.0, 1.0, 0.0)),       # C
        (92, (0.0, 1.0, 0.0)),        # D
        (610, (0.5, 0.0, 0.0)),       # E = mAB
        (31, (1.0, 0.5, 0.0)),        # F = mBC
        (555, (0.5, 0.5, 0.0)),       # G = mAC
        (222, (0.5, 1.0, 0.0)),       # H = mCD
        (77, (0.0, 0.5, 0.0)),        # I = mDA
        (990, (5.0, 5.0, 0.0)),       # unused
    ]
    cells = [
        (20, [700, 15, 404, 610, 31, 555]),
        (20, [700, 404, 92, 555, 222, 77]),
    ]
    boundaries = [
        (8, 1, [700, 92, 77]),
        (8, 2, [15, 404, 31]),
    ]
    return {
        "name": "T6",
        "dim": 2,
        "cell_type": 9,
        "nodes": nodes,
        "cells": cells,
        "boundaries": boundaries,
        "names": [(1, 1, "left"), (1, 2, "right"), (2, 20, "plate")],
        "expected_cell_coords": [
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0),
             (0.5, 0.0), (1.0, 0.5), (0.5, 0.5)],
            [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0),
             (0.5, 0.5), (0.5, 1.0), (0.0, 0.5)],
        ],
    }


def q8_template():
    nodes = [
        (1000, (0.0, 0.0, 0.0)),      # A
        (12, (1.0, 0.0, 0.0)),        # B
        (908, (1.0, 1.0, 0.0)),       # C
        (45, (0.0, 1.0, 0.0)),        # D
        (333, (0.5, 0.0, 0.0)),       # mAB
        (77, (1.0, 0.5, 0.0)),        # mBC
        (666, (0.5, 1.0, 0.0)),       # mCD
        (8, (0.0, 0.5, 0.0)),         # mDA
        (990, (5.0, 5.0, 0.0)),       # unused
    ]
    cells = [(30, [1000, 12, 908, 45, 333, 77, 666, 8])]
    boundaries = [
        (8, 1, [1000, 45, 8]),
        (8, 2, [12, 908, 77]),
    ]
    return {
        "name": "Q8",
        "dim": 2,
        "cell_type": 16,
        "nodes": nodes,
        "cells": cells,
        "boundaries": boundaries,
        "names": [(1, 1, "left"), (1, 2, "right"), (2, 30, "plate")],
        "expected_cell_coords": [
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
             (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)],
        ],
    }


def h8_template():
    nodes = [
        (900, (0.0, 0.0, 0.0)),   # A
        (31, (1.0, 0.0, 0.0)),    # B
        (707, (1.0, 1.0, 0.0)),   # C
        (54, (0.0, 1.0, 0.0)),    # D
        (120, (0.0, 0.0, 1.0)),   # E
        (2, (1.0, 0.0, 1.0)),     # F
        (808, (1.0, 1.0, 1.0)),   # G
        (66, (0.0, 1.0, 1.0)),    # H
        (990, (5.0, 5.0, 5.0)),   # unused
    ]
    cells = [(10, [900, 31, 707, 54, 120, 2, 808, 66])]
    boundaries = [
        (3, 1, [900, 54, 66, 120]),
        (3, 2, [31, 707, 808, 2]),
    ]
    return {
        "name": "H8",
        "dim": 3,
        "cell_type": 5,
        "nodes": nodes,
        "cells": cells,
        "boundaries": boundaries,
        "names": [(2, 1, "left"), (2, 2, "right"), (3, 10, "body")],
        "expected_cell_coords": [
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
             (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
             (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)],
        ],
    }


def t10_template():
    # Gmsh node 8 is m23 and node 9 is m13.
    nodes = [
        (100, (0.0, 0.0, 0.0)),      # p0
        (20, (1.0, 0.0, 0.0)),       # p1
        (300, (0.0, 1.0, 0.0)),      # p2
        (7, (0.0, 0.0, 1.0)),        # p3
        (45, (0.5, 0.0, 0.0)),       # g4 = m01
        (15, (0.5, 0.5, 0.0)),       # g5 = m12
        (88, (0.0, 0.5, 0.0)),       # g6 = m20
        (61, (0.0, 0.0, 0.5)),       # g7 = m03
        (33, (0.0, 0.5, 0.5)),       # g8 = m23 (Gmsh)
        (52, (0.5, 0.0, 0.5)),       # g9 = m13 (Gmsh)
        (990, (5.0, 5.0, 5.0)),      # unused
    ]
    cells = [(10, [100, 20, 300, 7, 45, 15, 88, 61, 33, 52])]
    boundaries = [
        # Face x=0, T6 order (vertices, m01, m12, m20).
        (9, 1, [100, 300, 7, 88, 33, 61]),
        # Face p1-p2-p3, T6 order.
        (9, 2, [20, 300, 7, 15, 33, 52]),
    ]
    return {
        "name": "T10",
        "dim": 3,
        "cell_type": 11,
        "nodes": nodes,
        "cells": cells,
        "boundaries": boundaries,
        "names": [
            (2, 1, "x0"),
            (2, 2, "load_face"),
            (3, 10, "body"),
        ],
        "expected_cell_coords": [
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
             (0.5, 0.0, 0.0), (0.5, 0.5, 0.0),
             (0.0, 0.5, 0.0), (0.0, 0.0, 0.5),
             (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)],
        ],
    }


TEMPLATES = {
    "Q4": q4_template,
    "H8": h8_template,
    "T6": t6_template,
    "Q8": q8_template,
    "T10": t10_template,
}


def _coordinate_text(value):
    return repr(float(value))


def _all_elements(template):
    elements = []
    for element_type, tag, node_ids in template["boundaries"]:
        elements.append((element_type, tag, list(node_ids)))
    for tag, node_ids in template["cells"]:
        elements.append((template["cell_type"], tag, list(node_ids)))
    return elements


def format_v22(template):
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]
    names = template["names"]
    if names:
        lines.append("$PhysicalNames")
        lines.append(str(len(names)))
        for dimension, tag, name in names:
            lines.append(f'{dimension} {tag} "{name}"')
        lines.append("$EndPhysicalNames")
    nodes = template["nodes"]
    lines.append("$Nodes")
    lines.append(str(len(nodes)))
    for node_id, (x, y, z) in nodes:
        lines.append(
            f"{node_id} {_coordinate_text(x)} {_coordinate_text(y)} "
            f"{_coordinate_text(z)}")
    lines.append("$EndNodes")
    elements = _all_elements(template)
    lines.append("$Elements")
    lines.append(str(len(elements)))
    for element_id, (element_type, tag, node_ids) in enumerate(
            elements, 1):
        lines.append(
            f"{element_id} {element_type} 2 {tag} 0 "
            + " ".join(str(node_id) for node_id in node_ids))
    lines.append("$EndElements")
    return "\n".join(lines) + "\n"


def format_v41(template):
    elements = _all_elements(template)
    dims = [ELEMENT_DIM[element_type] for element_type, _, _ in elements]
    target_dim = max(dims)
    entity_tag_by_key = {}
    entity_keys = []
    for element_type, tag, _ in elements:
        key = (ELEMENT_DIM[element_type], tag)
        if key not in entity_tag_by_key:
            entity_tag_by_key[key] = len(entity_keys) + 1
            entity_keys.append(key)
    node_entity_key = next(
        key for key in entity_keys if key[0] == target_dim)

    lines = ["$MeshFormat", "4.1 0 8", "$EndMeshFormat"]
    names = template["names"]
    if names:
        lines.append("$PhysicalNames")
        lines.append(str(len(names)))
        for dimension, tag, name in names:
            lines.append(f'{dimension} {tag} "{name}"')
        lines.append("$EndPhysicalNames")
    counts = [0, 0, 0, 0]
    for dimension, _ in entity_keys:
        counts[dimension] += 1
    lines.append("$Entities")
    lines.append(" ".join(str(count) for count in counts))
    for dimension, tag in sorted(
            entity_keys, key=lambda item: (item[0], entity_tag_by_key[item])):
        entity_tag = entity_tag_by_key[(dimension, tag)]
        physical = [tag] if tag != 0 else []
        if dimension == 0:
            lines.append(
                f"{entity_tag} 0.0 0.0 0.0 {len(physical)}"
                + ("" if not physical else " "
                   + " ".join(str(value) for value in physical)))
        else:
            lines.append(
                f"{entity_tag} 0.0 0.0 0.0 0.0 0.0 0.0 {len(physical)}"
                + ("" if not physical else " "
                   + " ".join(str(value) for value in physical))
                + " 0")
    lines.append("$EndEntities")

    nodes = template["nodes"]
    node_ids_all = [node_id for node_id, _ in nodes]
    node_dim, node_tag = node_entity_key
    node_entity = entity_tag_by_key[node_entity_key]
    lines.append("$Nodes")
    lines.append(
        f"1 {len(nodes)} {min(node_ids_all)} {max(node_ids_all)}")
    lines.append(f"{node_dim} {node_entity} 0 {len(nodes)}")
    for node_id, _ in nodes:
        lines.append(str(node_id))
    for _, (x, y, z) in nodes:
        lines.append(
            f"{_coordinate_text(x)} {_coordinate_text(y)} "
            f"{_coordinate_text(z)}")
    lines.append("$EndNodes")

    blocks = []
    element_id = 1
    for element_type, tag, node_ids in elements:
        dimension = ELEMENT_DIM[element_type]
        key = (dimension, tag, element_type)
        block = None
        for candidate in blocks:
            if candidate[0] == key:
                block = candidate
                break
        if block is None:
            block = [key, []]
            blocks.append(block)
        block[1].append((element_id, node_ids))
        element_id += 1
    element_ids_all = [
        item[0]
        for block in blocks
        for item in block[1]
    ]
    lines.append("$Elements")
    lines.append(
        f"{len(blocks)} {len(element_ids_all)} "
        f"{min(element_ids_all)} {max(element_ids_all)}")
    for (dimension, tag, element_type), items in blocks:
        entity_tag = entity_tag_by_key[(dimension, tag)]
        lines.append(
            f"{dimension} {entity_tag} {element_type} {len(items)}")
        for current_id, node_ids in items:
            lines.append(
                f"{current_id} "
                + " ".join(str(node_id) for node_id in node_ids))
    lines.append("$EndElements")
    return "\n".join(lines) + "\n"


def expected_groups(template):
    names = {
        (dimension, tag): name
        for dimension, tag, name in template["names"]
    }
    used_ids = sorted({
        node_id
        for _, node_ids in template["cells"]
        for node_id in node_ids
    })
    remap = {node_id: index for index, node_id in enumerate(used_ids)}
    cell_groups = {}
    for index, (tag, _) in enumerate(template["cells"]):
        if tag == 0:
            continue
        name = names.get((template["dim"], tag), str(tag))
        cell_groups.setdefault(name, []).append(index)
    boundary_groups = {}
    for element_type, tag, node_ids in template["boundaries"]:
        if tag == 0:
            continue
        dimension = ELEMENT_DIM[element_type]
        name = names.get((dimension, tag), str(tag))
        boundary_groups.setdefault(name, set()).update(
            remap[node_id] for node_id in node_ids)
    return (
        {
            name: tuple(sorted(indices))
            for name, indices in sorted(cell_groups.items())
        },
        {
            name: tuple(sorted(nodes))
            for name, nodes in sorted(boundary_groups.items())
        },
    )


class ReaderCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def write_fixture(self, template, fmt, name=None):
        filename = name or f"{template['name'].lower()}_{fmt}.msh"
        path = self.tmp / filename
        if fmt == "2.2":
            text = format_v22(template)
        else:
            text = format_v41(template)
        path.write_text(text, encoding="utf-8")
        return path

    def write_text(self, name, text):
        path = self.tmp / name
        path.write_text(text, encoding="utf-8")
        return path


class TestHigherOrderReader(ReaderCase):
    def test_public_exports(self):
        for name in (
                "GmshHigherOrderMesh", "read_gmsh_q4", "read_gmsh_h8",
                "read_gmsh_t6", "read_gmsh_q8", "read_gmsh_t10"):
            with self.subTest(name=name):
                self.assertIn(name, catory.__all__)
                self.assertTrue(hasattr(catory, name))

    def test_all_types_both_formats_round_trip(self):
        for fmt in ("2.2", "4.1"):
            for element_name, factory in TEMPLATES.items():
                with self.subTest(format=fmt, element=element_name):
                    template = factory()
                    path = self.write_fixture(template, fmt)
                    result = READERS[element_name](path)
                    self.assertIsInstance(result, GmshHigherOrderMesh)
                    self.assertEqual(result.element_type, element_name)
                    self.assertIsInstance(
                        result.mesh, MESH_CLASSES[element_name])

                    used_ids = sorted({
                        node_id
                        for _, node_ids in template["cells"]
                        for node_id in node_ids
                    })
                    coordinates = dict(template["nodes"])
                    expected_points = tuple(
                        coordinates[node_id][:2]
                        if template["dim"] == 2
                        else coordinates[node_id]
                        for node_id in used_ids)
                    self.assertEqual(result.mesh.points, expected_points)
                    remap = {
                        node_id: index
                        for index, node_id in enumerate(used_ids)
                    }
                    expected_cells = []
                    for _, node_ids in template["cells"]:
                        mapped = [remap[node_id] for node_id in node_ids]
                        if element_name == "T10":
                            mapped = mapped[:8] + [mapped[9], mapped[8]]
                        expected_cells.append(tuple(mapped))
                    self.assertEqual(
                        result.mesh.cells, tuple(expected_cells))
                    for cell, expected_coords in zip(
                            result.mesh.cells,
                            template["expected_cell_coords"]):
                        self.assertEqual(
                            [result.mesh.points[node] for node in cell],
                            expected_coords)

                    expected_cells_groups, expected_boundary = (
                        expected_groups(template))
                    self.assertEqual(
                        result.cell_groups, expected_cells_groups)
                    self.assertEqual(
                        result.boundary_node_groups, expected_boundary)

                    summary = result.to_dict()
                    self.assertEqual(summary["element_type"], element_name)
                    self.assertEqual(summary["mesh_type"],
                                     MESH_CLASSES[element_name].__name__)
                    self.assertEqual(summary["dimension"], template["dim"])
                    self.assertEqual(summary["n_nodes"],
                                     len(result.mesh.points))
                    self.assertEqual(summary["n_elements"],
                                     len(result.mesh.cells))
                    self.assertEqual(
                        summary["cell_groups"],
                        {name: list(indices)
                         for name, indices in sorted(
                             result.cell_groups.items())})
                    self.assertEqual(
                        summary["boundary_node_groups"],
                        {name: list(nodes)
                         for name, nodes in sorted(
                             result.boundary_node_groups.items())})
                    encoded = json.dumps(
                        summary, allow_nan=False, sort_keys=True)
                    self.assertEqual(json.loads(encoded), summary)

    def test_t10_swaps_gmsh_nodes_8_and_9(self):
        for fmt in ("2.2", "4.1"):
            with self.subTest(format=fmt):
                path = self.write_fixture(t10_template(), fmt)
                result = catory.read_gmsh_t10(path)
                cell = result.mesh.cells[0]
                points = result.mesh.points
                # Catory position 8 is m13, position 9 is m23.
                self.assertEqual(points[cell[8]], (0.5, 0.0, 0.5))
                self.assertEqual(points[cell[9]], (0.0, 0.5, 0.5))
                self.assertEqual(points[cell[4]], (0.5, 0.0, 0.0))
                self.assertEqual(points[cell[5]], (0.5, 0.5, 0.0))
                self.assertEqual(points[cell[6]], (0.0, 0.5, 0.0))
                self.assertEqual(points[cell[7]], (0.0, 0.0, 0.5))

    def test_frozen_result(self):
        path = self.write_fixture(q4_template(), "2.2")
        result = catory.read_gmsh_q4(path)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.element_type = "H8"

    def test_numeric_fallback_and_quoted_names(self):
        for fmt in ("2.2", "4.1"):
            with self.subTest(format=fmt):
                template = q4_template()
                template["names"] = [
                    (1, 1, "left edge"),
                    (2, 10, "plate body"),
                ]
                path = self.write_fixture(
                    template, fmt, name=f"fallback_{fmt}.msh")
                result = catory.read_gmsh_q4(path)
                self.assertEqual(
                    result.cell_groups, {"plate body": (0,)})
                self.assertEqual(
                    set(result.boundary_node_groups.keys()),
                    {"left edge", "2"})
                self.assertEqual(
                    result.boundary_node_groups["2"], (0, 2))

    def test_v41_multiple_physical_tags_on_one_entity(self):
        text = """$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
1 1 "left"
2 10 "plate"
2 11 "plate2"
$EndPhysicalNames
$Entities
0 1 1 0
1 0 0 0 0 1 0 1 1 0
2 0 0 0 1 1 0 2 10 11 0
$EndEntities
$Nodes
1 4 10 40
2 2 0 4
10
20
30
40
0.0 0.0 0.0
1.0 0.0 0.0
1.0 1.0 0.0
0.0 1.0 0.0
$EndNodes
$Elements
2 2 1 2
1 1 1 1
1 10 40
2 2 3 1
2 10 20 30 40
$EndElements
"""
        path = self.write_text("multi_tag.msh", text)
        result = catory.read_gmsh_q4(path)
        self.assertEqual(
            result.cell_groups, {"plate": (0,), "plate2": (0,)})
        self.assertEqual(result.boundary_node_groups, {"left": (0, 3)})

    def test_tiny_z_within_tolerance_is_accepted(self):
        template = q4_template()
        template["nodes"] = [
            (node_id, (x, y, 1e-13 if node_id == 501 else z))
            for node_id, (x, y, z) in template["nodes"]
        ]
        path = self.write_fixture(template, "2.2")
        result = catory.read_gmsh_q4(path)
        self.assertEqual(len(result.mesh.points), 4)


def _node_index(points, target):
    return points.index(target)


class TestEndToEndSolves(ReaderCase):
    def test_q4_solves_uniform_tension(self):
        young = 1.0e6
        poisson = 0.3
        load = 1200.0
        for fmt in ("2.2", "4.1"):
            with self.subTest(format=fmt):
                path = self.write_fixture(q4_template(), fmt)
                mesh = catory.read_gmsh_q4(path).mesh
                points = mesh.points
                fixed = [
                    (_node_index(points, (0.0, 0.0)), "x"),
                    (_node_index(points, (0.0, 0.0)), "y"),
                    (_node_index(points, (0.0, 1.0)), "x"),
                ]
                forces = {
                    (_node_index(points, (1.0, 0.0)), "x"): 0.5 * load,
                    (_node_index(points, (1.0, 1.0)), "x"): 0.5 * load,
                }
                result = catory.solve_q4(
                    mesh, young_Pa=young, poisson=poisson,
                    fixed_dofs=fixed, nodal_forces=forces)
                sxx, syy, sxy, _vm = result.element_stresses_Pa[0]
                self.assertAlmostEqual(sxx, load, delta=1e-6 * load)
                self.assertAlmostEqual(syy, 0.0, delta=1e-6 * load)
                self.assertAlmostEqual(sxy, 0.0, delta=1e-6 * load)
                ux = result.displacements[
                    _node_index(points, (1.0, 0.0))][0]
                self.assertAlmostEqual(
                    ux, load / young, delta=1e-6 * load / young)

    def test_t6_solves_uniform_tension(self):
        young = 1.0e6
        poisson = 0.3
        load = 1200.0
        for fmt in ("2.2", "4.1"):
            with self.subTest(format=fmt):
                path = self.write_fixture(t6_template(), fmt)
                mesh = catory.read_gmsh_t6(path).mesh
                points = mesh.points
                fixed = [
                    (_node_index(points, (0.0, 0.0)), "x"),
                    (_node_index(points, (0.0, 0.0)), "y"),
                    (_node_index(points, (0.0, 0.5)), "x"),
                    (_node_index(points, (0.0, 1.0)), "x"),
                ]
                forces = {
                    (_node_index(points, (1.0, 0.0)), "x"): load / 6.0,
                    (_node_index(points, (1.0, 0.5)), "x"): 2.0 * load / 3.0,
                    (_node_index(points, (1.0, 1.0)), "x"): load / 6.0,
                }
                result = catory.solve_t6(
                    mesh, young_Pa=young, poisson=poisson,
                    fixed_dofs=fixed, nodal_forces=forces)
                for stress in result.element_stresses_Pa:
                    sxx, syy, sxy, _vm = stress
                    self.assertAlmostEqual(sxx, load, delta=1e-6 * load)
                    self.assertAlmostEqual(syy, 0.0, delta=1e-5 * load)
                    self.assertAlmostEqual(sxy, 0.0, delta=1e-5 * load)
                ux = result.displacements[
                    _node_index(points, (1.0, 0.0))][0]
                self.assertAlmostEqual(
                    ux, load / young, delta=1e-6 * load / young)

    def test_q8_solves_uniform_tension(self):
        young = 1.0e6
        poisson = 0.3
        load = 1200.0
        for fmt in ("2.2", "4.1"):
            with self.subTest(format=fmt):
                path = self.write_fixture(q8_template(), fmt)
                mesh = catory.read_gmsh_q8(path).mesh
                points = mesh.points
                fixed = [
                    (_node_index(points, (0.0, 0.0)), "x"),
                    (_node_index(points, (0.0, 0.0)), "y"),
                    (_node_index(points, (0.0, 0.5)), "x"),
                    (_node_index(points, (0.0, 1.0)), "x"),
                ]
                forces = {
                    (_node_index(points, (1.0, 0.0)), "x"): load / 6.0,
                    (_node_index(points, (1.0, 0.5)), "x"): 2.0 * load / 3.0,
                    (_node_index(points, (1.0, 1.0)), "x"): load / 6.0,
                }
                result = catory.solve_q8(
                    mesh, young_Pa=young, poisson=poisson,
                    fixed_dofs=fixed, nodal_forces=forces)
                sxx, syy, sxy, _vm = result.element_stresses_Pa[0]
                self.assertAlmostEqual(sxx, load, delta=1e-6 * load)
                self.assertAlmostEqual(syy, 0.0, delta=1e-5 * load)
                self.assertAlmostEqual(sxy, 0.0, delta=1e-5 * load)
                ux = result.displacements[
                    _node_index(points, (1.0, 0.0))][0]
                self.assertAlmostEqual(
                    ux, load / young, delta=1e-6 * load / young)

    def test_h8_solves_uniform_tension(self):
        young = 1.0e6
        poisson = 0.3
        load = 1200.0
        for fmt in ("2.2", "4.1"):
            with self.subTest(format=fmt):
                path = self.write_fixture(h8_template(), fmt)
                mesh = catory.read_gmsh_h8(path).mesh
                points = mesh.points
                fixed = []
                for y in (0.0, 1.0):
                    for z in (0.0, 1.0):
                        fixed.append(
                            (_node_index(points, (0.0, y, z)), "x"))
                fixed.append((_node_index(points, (0.0, 0.0, 0.0)), "y"))
                fixed.append((_node_index(points, (0.0, 0.0, 0.0)), "z"))
                fixed.append((_node_index(points, (0.0, 0.0, 1.0)), "y"))
                forces = {}
                for y in (0.0, 1.0):
                    for z in (0.0, 1.0):
                        forces[(_node_index(points, (1.0, y, z)), "x")] = (
                            load / 4.0)
                result = catory.solve_h8(
                    mesh, young_Pa=young, poisson=poisson,
                    fixed_dofs=fixed, nodal_forces=forces)
                stress = result.element_stresses_Pa[0]
                self.assertAlmostEqual(stress[0], load, delta=1e-6 * load)
                self.assertAlmostEqual(stress[1], 0.0, delta=1e-5 * load)
                self.assertAlmostEqual(stress[2], 0.0, delta=1e-5 * load)
                self.assertAlmostEqual(stress[3], 0.0, delta=1e-5 * load)
                self.assertAlmostEqual(stress[4], 0.0, delta=1e-5 * load)
                self.assertAlmostEqual(stress[5], 0.0, delta=1e-5 * load)
                ux = result.displacements[
                    _node_index(points, (1.0, 0.0, 0.0))][0]
                self.assertAlmostEqual(
                    ux, load / young, delta=1e-6 * load / young)

    def test_t10_solves_uniform_tension(self):
        young = 1.0e6
        poisson = 0.3
        load = 1200.0
        for fmt in ("2.2", "4.1"):
            with self.subTest(format=fmt):
                path = self.write_fixture(t10_template(), fmt)
                mesh = catory.read_gmsh_t10(path).mesh
                points = mesh.points
                fixed = set()
                for x, y, z in (
                        (0.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                        (0.0, 0.0, 1.0), (0.0, 0.5, 0.0),
                        (0.0, 0.0, 0.5), (0.0, 0.5, 0.5)):
                    fixed.add((_node_index(points, (x, y, z)), 0))
                for x, y, z in (
                        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                        (0.0, 0.0, 1.0), (0.5, 0.0, 0.0),
                        (0.0, 0.0, 0.5), (0.5, 0.0, 0.5)):
                    fixed.add((_node_index(points, (x, y, z)), 1))
                for x, y, z in (
                        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                        (0.0, 1.0, 0.0), (0.5, 0.0, 0.0),
                        (0.5, 0.5, 0.0), (0.0, 0.5, 0.0)):
                    fixed.add((_node_index(points, (x, y, z)), 2))
                forces = {
                    (_node_index(points, (0.5, 0.5, 0.0)), 0): load / 6.0,
                    (_node_index(points, (0.0, 0.5, 0.5)), 0): load / 6.0,
                    (_node_index(points, (0.5, 0.0, 0.5)), 0): load / 6.0,
                }
                result = catory.solve_t10(
                    mesh, young_Pa=young, poisson=poisson,
                    fixed_dofs=sorted(fixed), nodal_forces=forces)
                stress = result.element_stresses_Pa[0]
                self.assertAlmostEqual(stress[0], load, delta=1e-5 * load)
                self.assertAlmostEqual(stress[1], 0.0, delta=1e-4 * load)
                self.assertAlmostEqual(stress[2], 0.0, delta=1e-4 * load)
                self.assertAlmostEqual(stress[3], 0.0, delta=1e-4 * load)
                self.assertAlmostEqual(stress[4], 0.0, delta=1e-4 * load)
                self.assertAlmostEqual(stress[5], 0.0, delta=1e-4 * load)
                p1 = _node_index(points, (1.0, 0.0, 0.0))
                p2 = _node_index(points, (0.0, 1.0, 0.0))
                p3 = _node_index(points, (0.0, 0.0, 1.0))
                self.assertAlmostEqual(
                    result.displacements[p1][0],
                    load / young, delta=1e-5 * load / young)
                self.assertAlmostEqual(
                    result.displacements[p2][1],
                    -poisson * load / young,
                    delta=1e-5 * load / young)
                self.assertAlmostEqual(
                    result.displacements[p3][2],
                    -poisson * load / young,
                    delta=1e-5 * load / young)


class TestRefusals(ReaderCase):
    def q4_v22_text(self):
        return format_v22(q4_template())

    def q4_v41_text(self):
        return format_v41(q4_template())

    def test_rejects_symlink(self):
        target = self.write_fixture(q4_template(), "2.2")
        link = self.tmp / "link.msh"
        os.symlink(target, link)
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(link)
        self.assertIn("symbolic link", str(caught.exception).lower())
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(str(link))

    def test_rejects_fifo_without_blocking(self):
        fifo = self.tmp / "pipe.msh"
        os.mkfifo(fifo)
        started = time.monotonic()
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(fifo)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.0)
        self.assertIn("regular", str(caught.exception).lower())

    def test_rejects_directory_and_missing_file(self):
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(self.tmp)
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(self.tmp / "missing.msh")

    def test_rejects_unsafe_paths(self):
        valid = str(self.write_fixture(q4_template(), "2.2"))
        for unsafe in (
                "//" + valid.lstrip("/"),
                valid + "\x00",
                valid + "\n",
                valid + "\t",
                "",
                "bad\x7fpath"):
            with self.subTest(path=repr(unsafe)):
                with self.assertRaises(catory.ModelError):
                    catory.read_gmsh_q4(unsafe)

    def test_rejects_binary_and_non_utf8(self):
        valid = self.q4_v22_text()
        paths = [
            ("nul.msh", valid.encode("utf-8") + b"\x00"),
            ("latin1.msh", b"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n\xff\xfe"),
        ]
        for name, data in paths:
            with self.subTest(name=name):
                path = self.tmp / name
                path.write_bytes(data)
                with self.assertRaises(catory.ModelError):
                    catory.read_gmsh_q4(path)
        binary_fmt = self.write_text(
            "fmt_binary.msh",
            valid.replace("2.2 0 8", "2.2 1 8", 1))
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(binary_fmt)
        self.assertIn("binary", str(caught.exception).lower())

    def test_rejects_unsupported_version(self):
        path = self.write_text(
            "v3.msh", self.q4_v22_text().replace("2.2 0 8", "3.0 0 8", 1))
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(path)
        self.assertIn("3.0", str(caught.exception))

    def test_rejects_parametric_v41(self):
        lines = self.q4_v41_text().splitlines()
        nodes_start = lines.index("$Nodes")
        header = lines[nodes_start + 2].split()
        self.assertEqual(header[2], "0")
        header[2] = "1"
        lines[nodes_start + 2] = " ".join(header)
        path = self.write_text("parametric.msh", "\n".join(lines) + "\n")
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(path)
        self.assertIn("parametric", str(caught.exception).lower())

    def test_rejects_non_zero_z_in_2d(self):
        path = self.write_text(
            "z.msh",
            self.q4_v22_text().replace(
                "501 0.0 0.0 0.0", "501 0.0 0.0 1e-6", 1))
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(path)
        self.assertIn("z", str(caught.exception).lower())

    def test_rejects_missing_and_duplicate_node_ids(self):
        missing_path = self.write_text(
            "missing.msh",
            self.q4_v22_text().replace(
                "3 3 2 10 0 501 17 233 88",
                "3 3 2 10 0 999999 17 233 88", 1))
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(missing_path)
        self.assertIn("999999", str(caught.exception))

        duplicate_path = self.write_text(
            "duplicate.msh",
            self.q4_v22_text().replace(
                "233 1.0 1.0 0.0", "501 1.0 1.0 0.0", 1))
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(duplicate_path)
        self.assertIn("duplicate node", str(caught.exception).lower())

    def test_rejects_empty_target_elements(self):
        template = q4_template()
        template["cells"] = []
        path = self.write_fixture(template, "2.2", name="boundary_only.msh")
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(path)
        self.assertIn("no Q4", str(caught.exception))
        path41 = self.write_fixture(
            template, "4.1", name="boundary_only_41.msh")
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(path41)

    def test_rejects_corrupted_counts(self):
        text = self.q4_v22_text()
        bad_nodes = self.write_text(
            "bad_nodes.msh",
            text.replace("$Nodes\n5\n", "$Nodes\n6\n", 1))
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(bad_nodes)
        bad_elements = self.write_text(
            "bad_elements.msh",
            text.replace("$Elements\n3\n", "$Elements\n4\n", 1))
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(bad_elements)
        bad_names = self.write_text(
            "bad_names.msh",
            text.replace(
                "$PhysicalNames\n3\n", "$PhysicalNames\n4\n", 1))
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(bad_names)

        lines = self.q4_v41_text().splitlines()
        nodes_start = lines.index("$Nodes")
        fields = lines[nodes_start + 1].split()
        fields[1] = str(int(fields[1]) + 1)
        lines[nodes_start + 1] = " ".join(fields)
        bad_v41_nodes = self.write_text(
            "bad_v41_nodes.msh", "\n".join(lines) + "\n")
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(bad_v41_nodes)

        lines = self.q4_v41_text().splitlines()
        elements_start = lines.index("$Elements")
        lines[elements_start + 1] = "99 3 1 3"
        bad_v41_blocks = self.write_text(
            "bad_v41_blocks.msh", "\n".join(lines) + "\n")
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(bad_v41_blocks)

    def test_rejects_nonfinite_coordinates(self):
        for bad in ("nan", "inf", "-inf"):
            with self.subTest(value=bad):
                path = self.write_text(
                    f"nonfinite_{bad}.msh",
                    self.q4_v22_text().replace(
                        "501 0.0 0.0 0.0", f"501 {bad} 0.0 0.0", 1))
                with self.assertRaises(catory.ModelError):
                    catory.read_gmsh_q4(path)

    def test_rejects_missing_and_duplicate_sections(self):
        text = self.q4_v22_text()
        missing_format = self.write_text(
            "missing_format.msh",
            text.replace(
                "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n", "", 1))
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(missing_format)
        duplicate_nodes = self.write_text(
            "duplicate_nodes.msh",
            text.replace(
                "$EndNodes\n",
                "$EndNodes\n$Nodes\n1\n1 0 0 0\n$EndNodes\n", 1))
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(duplicate_nodes)
        start = text.index("$Nodes")
        end = text.index("$EndNodes") + len("$EndNodes\n")
        missing_nodes = self.write_text(
            "missing_nodes.msh", text[:start] + text[end:])
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(missing_nodes)
        v41_text = self.q4_v41_text()
        start = v41_text.index("$Entities")
        end = v41_text.index("$EndEntities") + len("$EndEntities\n")
        missing_entities = self.write_text(
            "missing_entities.msh",
            v41_text[:start] + v41_text[end:])
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(missing_entities)
        self.assertIn("Entities", str(caught.exception))

    def test_rejects_unknown_element_type_and_entities(self):
        path = self.write_text(
            "unknown_type.msh",
            self.q4_v22_text().replace("3 3 2 10 0", "3 99 2 10 0", 1))
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(path)
        self.assertIn("99", str(caught.exception))

        lines = self.q4_v41_text().splitlines()
        nodes_start = lines.index("$Nodes")
        fields = lines[nodes_start + 2].split()
        fields[1] = "9999"
        lines[nodes_start + 2] = " ".join(fields)
        undeclared = self.write_text(
            "undeclared_entity.msh", "\n".join(lines) + "\n")
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(undeclared)
        self.assertIn("undeclared entity", str(caught.exception))

    def test_rejects_duplicate_element_ids_and_cells(self):
        text = self.q4_v22_text()
        duplicate_id = self.write_text(
            "duplicate_element_id.msh",
            text.replace("\n3 3 2 10 0", "\n2 3 2 10 0", 1))
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(duplicate_id)
        self.assertIn("duplicate element id", str(caught.exception))

        template = q4_template()
        template["cells"].append((10, [501, 17, 233, 88]))
        duplicate_cell = self.write_fixture(
            template, "2.2", name="duplicate_cell.msh")
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(duplicate_cell)
        self.assertIn("duplicate cell", str(caught.exception))

    def test_rejects_conflicting_physical_names(self):
        template = q4_template()
        template["names"] = [
            (1, 1, "same"), (1, 2, "same"), (2, 10, "plate"),
        ]
        path = self.write_fixture(
            template, "2.2", name="conflict.msh")
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(path)

        template = q4_template()
        template["names"] = [
            (1, 1, "same"), (1, 2, "right"), (2, 10, "same"),
        ]
        path = self.write_fixture(
            template, "4.1", name="collision.msh")
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(path)

    def test_rejects_excessive_declared_counts(self):
        path = self.write_text(
            "huge_nodes.msh",
            self.q4_v22_text().replace(
                "$Nodes\n5\n", "$Nodes\n2000000\n", 1))
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(path)
        path = self.write_text(
            "huge_elements.msh",
            self.q4_v22_text().replace(
                "$Elements\n3\n", "$Elements\n2000000\n", 1))
        with self.assertRaises(catory.ModelError):
            catory.read_gmsh_q4(path)
        oversized = self.tmp / "oversized.msh"
        with open(oversized, "wb") as stream:
            stream.truncate(64 * 1024 * 1024 + 1)
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(oversized)
        self.assertIn("too large", str(caught.exception).lower())

    def test_rejects_boundary_node_missing_from_target_cells(self):
        text = self.q4_v22_text().replace(
            "1 1 2 1 0 501 88", "1 1 2 1 0 990 88", 1)
        path = self.write_text("orphan_boundary.msh", text)
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(path)
        self.assertIn("boundary element", str(caught.exception))

    def test_huge_integer_tokens_do_not_leak_into_diagnostics(self):
        huge = "9" * 5001
        v22 = self.q4_v22_text()
        v41 = self.q4_v41_text()
        cases = {
            "v22_node_count": v22.replace(
                "$Nodes\n5\n", f"$Nodes\n{huge}\n", 1),
            "v41_node_count": v41.replace(
                "$Nodes\n1 5 17 990\n",
                f"$Nodes\n1 {huge} 17 990\n", 1),
            "v22_node_id": v22.replace(
                "501 0.0 0.0 0.0", f"{huge} 0.0 0.0 0.0", 1),
            "v41_node_id": v41.replace(
                "\n501\n", f"\n{huge}\n", 1),
            "v22_physical_tag": v22.replace(
                " 2 10 0 ", f" 2 {huge} 0 ", 1),
            "v41_physical_tag": v41.replace(
                " 1 10 0\n", f" 1 {huge} 0\n", 1),
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                self.assertNotEqual(text, v22 if "v22" in name else v41)
                path = self.write_text(f"{name}.msh", text)
                with self.assertRaises(catory.ModelError) as caught:
                    catory.read_gmsh_q4(path)
                message = str(caught.exception)
                self.assertLess(len(message), 256)
                self.assertNotIn(huge[:40], message)

    def test_rejects_duplicate_physical_tags_on_v41_entity(self):
        text = self.q4_v41_text().replace(
            "0.0 0.0 0.0 0.0 0.0 0.0 1 10 0\n",
            "0.0 0.0 0.0 0.0 0.0 0.0 2 10 10 0\n", 1)
        path = self.write_text("duplicate_physical_tags.msh", text)
        with self.assertRaises(catory.ModelError) as caught:
            catory.read_gmsh_q4(path)
        self.assertIn(
            "duplicate physical tag on entity", str(caught.exception))

    def test_group_membership_expansion_is_bounded(self):
        from unittest import mock

        template = q4_template()
        v22 = self.write_fixture(template, "2.2", "membership_v22.msh")
        v41 = self.write_fixture(template, "4.1", "membership_v41.msh")
        with mock.patch(
                "catory.gmsh_elements.MAX_GROUP_MEMBERSHIPS", 5):
            catory.read_gmsh_q4(v22)
            catory.read_gmsh_q4(v41)
        with mock.patch(
                "catory.gmsh_elements.MAX_GROUP_MEMBERSHIPS", 4):
            for path in (v22, v41):
                with self.assertRaises(catory.ModelError) as caught:
                    catory.read_gmsh_q4(path)
                self.assertIn(
                    "membership limit", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
