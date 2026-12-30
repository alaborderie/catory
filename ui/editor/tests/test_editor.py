"""Tests légers de l'éditeur de modèle : aucun solveur, aucun build."""

import contextlib
import copy
from fractions import Fraction
import inspect
import io
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    Constraint, EdgePressure, EditorError, EditorModel, ElasticMaterial,
    MATERIAL_FORMAT_VERSION, MaterialAssignment, provenance,
    GmshError, Groups, ModelError, NodalForce, Node, OutputError, Triangle, UnitError,
    import_gmsh, parse_gmsh_text, read_gmsh,
)
from ui.editor import model as editor_model  # noqa: E402
from ui.editor import run as editor_run  # noqa: E402

EXAMPLE_MSH = REPO_ROOT / "ui" / "editor" / "examples" / "traction_strip.msh"
EDITOR_RUN = REPO_ROOT / "ui" / "editor" / "run.py"
EXAMPLE_SCRIPT = REPO_ROOT / "ui" / "editor" / "examples" / "traction_strip.py"
CANTILEVER_MSH = (
    REPO_ROOT / "ui" / "editor" / "examples" / "cantilever_2d.msh")
CANTILEVER_SCRIPT = (
    REPO_ROOT / "ui" / "editor" / "examples" / "cantilever_2d.py")


def make_msh(nodes, elements, physical_names=None, format_line="2.2 0 8",
             extra=""):
    lines = ["$MeshFormat", format_line, "$EndMeshFormat"]
    if physical_names is not None:
        lines += ["$PhysicalNames", str(len(physical_names))]
        lines += physical_names
        lines += ["$EndPhysicalNames"]
    lines += ["$Nodes", str(len(nodes))] + nodes + ["$EndNodes"]
    lines += ["$Elements", str(len(elements))] + elements + ["$EndElements"]
    return "\n".join(lines) + "\n" + extra


BASE_NODES = ["1 0 0 0", "2 1 0 0", "3 0 1 0"]
BASE_ELEMENTS = ["1 2 0 1 2 3"]


def base_msh(**kwargs):
    return make_msh(BASE_NODES, BASE_ELEMENTS, **kwargs)


def function_line(function, needle, occurrence=1):
    """Ligne source (1-based) de `needle` dans le corps de `function`."""
    lines, start = inspect.getsourcelines(function)
    seen = 0
    for offset, line in enumerate(lines):
        if needle in line:
            seen += 1
            if seen == occurrence:
                return start + offset
    raise AssertionError(f"motif introuvable : {needle!r}")


def interrupt_trace(function, line, nth=1):
    """Trace Python qui lève KeyboardInterrupt à la ligne donnée."""
    count = [0]

    def trace(frame, event, arg):
        if frame.f_code is not function.__code__:
            return None
        if event == "line" and frame.f_lineno == line:
            count[0] += 1
            if count[0] == nth:
                raise KeyboardInterrupt()
        return trace

    return trace


def sample_model():
    return EditorModel(
        [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0), Node(3, 0.0, 1.0)],
        [Triangle(1, 1, 2, 3)],
        ElasticMaterial(210e9, 0.3),
        0.01,
        constraints=[Constraint(1, "x", 0.0)],
        forces=[NodalForce(2, "x", 1000.0), NodalForce(2, "x", 0.5)],
        groups=Groups(nodes={"coin": (1,)}, edges={"bas": ((1, 2),)},
                      cells={"plaque": (1,)}),
    )


def nonuniform_model():
    return EditorModel(
        [Node(1, 0.0, 0.0), Node(2, 0.0, 1.0), Node(3, 0.0, 4.0),
         Node(4, 1.0, 0.0), Node(5, 1.0, 1.0), Node(6, 1.0, 4.0)],
        [Triangle(1, 1, 4, 5), Triangle(2, 1, 5, 2),
         Triangle(3, 2, 5, 6), Triangle(4, 2, 6, 3)],
        ElasticMaterial(210e9, 0.3),
        0.01,
        groups=Groups(
            nodes={"gauche": (1, 2, 3)},
            edges={"bord": ((1, 2), (2, 3))},
            cells={"bande": (1, 2, 3, 4)},
        ),
    )


class ArticulationMechanismTests(unittest.TestCase):
    points = {1: (0, 0), 2: (-1, 0), 3: (0, -1), 4: (1, 0),
              5: (0, 1), 6: (1, -1)}
    base = ((1, 2, 3), (1, 4, 5))
    fixed = ((2, "x"), (2, "y"), (3, "y"))

    def assembly(self, cells, supports, *, points=None, scale=1, offset=0,
                 reverse_ids=False):
        if points is None:
            points = self.points
        ids = sorted({n for cell in cells for n in cell}, reverse=reverse_ids)
        index = {n: i for i, n in enumerate(ids, 1)}
        nodes = [Node(index[n], offset + scale * points[n][0],
                      offset + scale * points[n][1]) for n in ids]
        triangles = [Triangle(i, *(index[n] for n in cell))
                     for i, cell in enumerate(cells, 1)]
        return EditorModel(
            nodes, triangles, ElasticMaterial(210e9, 0.3), 0.01,
            constraints=[Constraint(index[n], axis, 0.0)
                         for n, axis in supports])

    def assert_mechanism(self, model):
        with self.assertRaises(ModelError) as caught:
            model.validate_ready_for_solve()
        self.assertIn("articulation", str(caught.exception))
        self.assertIn("nœud", str(caught.exception))

    def test_pivot_geometry_scale_translation_and_orientation(self):
        cases = (
            ("pin", self.base, (), 1),
            ("radial", self.base, ((4, "x"),), 1),
            ("tangential", self.base, ((4, "y"),), 0),
            ("two pins", self.base + ((3, 6, 4),), (), 0),
            ("shared edge", self.base + ((1, 3, 4),), (), 0),
            ("fix pivot", self.base, ((1, "x"), (1, "y")), 1),
            ("x tangent", self.base, ((5, "x"),), 0),
            ("y radial", self.base, ((5, "y"),), 1),
        )
        for label, cells, extra, want in cases:
            for scale, offset in ((1, 0), (1e-3, 0), (1, 2**30)):
                for reverse in (False, True):
                    with self.subTest(case=label, scale=scale, offset=offset,
                                      reverse=reverse):
                        ordered = ([t[::-1] for t in reversed(cells)]
                                   if reverse else cells)
                        model = self.assembly(ordered, self.fixed + extra,
                                              scale=scale, offset=offset)
                        if want:
                            self.assert_mechanism(model)
                        else:
                            model.validate_ready_for_solve()

    def test_three_triangle_chain_all_supports(self):
        points = {**self.points, 6: (2, 0), 7: (2, 1)}
        cells = self.base + ((4, 6, 7),)
        # Pour les rotations absolues b et c des deux derniers triangles,
        # u4=(0,b), u5=(-b,0), u6=(0,b+c), u7=(-c,b+c).
        dofs = [(n, axis) for n in range(4, 8) for axis in ("x", "y")]
        accepted = {}
        for mask in range(256):
            extra = tuple(dof for i, dof in enumerate(dofs) if mask & (1 << i))
            with self.subTest(extra=extra):
                b = (4, "y") in extra or (5, "x") in extra
                c = (7, "x") in extra
                total = (6, "y") in extra or (7, "y") in extra
                model = self.assembly(cells, self.fixed + extra, points=points)
                if sum((b, c, total)) >= 2:
                    model.validate_ready_for_solve()
                    accepted[extra] = True
                else:
                    self.assert_mechanism(model)
                    accepted[extra] = False
        self.assertEqual(list(accepted.values()).count(True), 192)
        self.assertEqual(list(accepted.values()).count(False), 64)
        self.assertFalse(accepted[((6, "y"),)])
        self.assertFalse(accepted[((6, "y"), (7, "y"))])
        self.assertTrue(accepted[((6, "y"), (7, "x"))])
        self.assertTrue(accepted[((4, "y"), (6, "y"))])

    def test_three_branches_with_free_leaf_or_root(self):
        points = {**self.points, 6: (-1, 1), 7: (-1, 2)}
        cells = self.base + ((1, 6, 7),)
        supports = self.fixed + ((4, "y"),)
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                ordered = cells[::-1] if reverse else cells
                self.assert_mechanism(self.assembly(
                    ordered, supports, points=points, reverse_ids=reverse))
                stable = self.assembly(ordered, supports + ((6, "y"),),
                                       points=points, reverse_ids=reverse)
                stable.validate_ready_for_solve()

    def test_stable_mesh_cycle(self):
        points = {1: (0, 0), 2: (-1, -1), 3: (1, -1),
                  4: (1, 1), 5: (-1, 1)}
        cells = ((1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2))
        self.assembly(cells, self.fixed, points=points).validate_ready_for_solve()

    def test_long_chain_free_then_stabilized(self):
        count = 1200
        points = {1: (0, 0)}
        cells = []
        supports = [(1, "x"), (1, "y")]
        for i in range(count):
            left = 2 * i + 1
            points[left + 1] = (i, 1)
            points[left + 2] = (i + 1, 0)
            cells.append((left, left + 2, left + 1))
            # Pivot gauche immobile : uy à droite vaut la rotation du
            # maillon. L'annuler immobilise donc le pivot gauche suivant.
            supports.append((left + 2, "y"))
        self.assert_mechanism(self.assembly(cells, supports[:-1], points=points))
        stable = self.assembly(cells, supports, points=points)
        stable.validate_ready_for_solve()

    def test_unsupported_assembly_remains_editable(self):
        model = self.assembly(self.base, ())
        model.validate()
        plane = model.to_plane_text()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "articulation.json"
            model.save(path)
            loaded = EditorModel.load(path)
        self.assertEqual(loaded.to_dict(), model.to_dict())
        self.assertEqual(loaded.to_plane_text(), plane)
        with self.assertRaises(ModelError):
            loaded.validate_ready_for_solve()


class GmshImportTests(unittest.TestCase):
    def test_valid_mm_example_import(self):
        mesh = read_gmsh(EXAMPLE_MSH, unit="mm")
        self.assertEqual(mesh.source_unit, "mm")
        self.assertEqual(
            [(n.id, n.x_m, n.y_m) for n in mesh.nodes],
            [(1, 0.0, 0.0), (2, 1.0, 0.0), (3, 0.0, 0.2),
             (4, 1.0, 0.2)])
        self.assertEqual([t.nodes for t in mesh.triangles],
                         [(1, 2, 4), (1, 4, 3)])
        self.assertEqual(mesh.groups.nodes, {"bottom_left": (1,)})
        self.assertEqual(mesh.groups.edges, {
            "bottom": ((1, 2),), "left": ((1, 3),),
            "right": ((2, 4),), "top": ((3, 4),),
        })
        self.assertEqual(mesh.groups.cells, {"body": (1, 2)})
        model = import_gmsh(
            EXAMPLE_MSH, unit="mm", E_Pa=210e9, nu=0.3,
            thickness_m=0.01)
        self.assertEqual(model.material, ElasticMaterial(210e9, 0.3))
        self.assertEqual(model.thickness_m, 0.01)
        self.assertEqual(model.groups, mesh.groups)
        self.assertEqual(model.constraints, [])
        self.assertEqual(model.forces, [])

    def test_m_unit_keeps_values(self):
        mesh = read_gmsh(EXAMPLE_MSH, unit="m")
        self.assertEqual(mesh.nodes[1].x_m, 1000.0)
        self.assertEqual(mesh.nodes[3].y_m, 200.0)

    def test_noncontiguous_ids_numeric_groups_and_winding(self):
        nodes = ["10 0 0 0", "20 1 0 0", "30 1 1 0", "40 0 1 0"]
        elements = [
            "50 2 0 30 20 10", "51 2 0 30 40 10",
            "70 1 1 5 10 40",
            "71 15 1 6 10",
        ]
        names = ['1 5 "bord gauche"', '0 6 "coin"']
        mesh = parse_gmsh_text(
            make_msh(nodes, elements, names), unit="m")
        self.assertEqual([n.id for n in mesh.nodes], [1, 2, 3, 4])
        self.assertEqual(mesh.nodes[2].x_m, 1.0)
        self.assertEqual(mesh.nodes[2].y_m, 1.0)
        # Ordre des triangles = ordre des éléments de type 2, orientation
        # conservée, identifiants renumérotés 1..n.
        self.assertEqual([t.nodes for t in mesh.triangles],
                         [(3, 2, 1), (3, 4, 1)])
        self.assertEqual(mesh.groups.nodes, {"coin": (1,)})
        self.assertEqual(mesh.groups.edges, {"bord gauche": ((1, 4),)})
        self.assertEqual(mesh.groups.cells, {})

    def test_numeric_fallback_group_names(self):
        elements = ["1 1 1 1 1 2", "2 2 1 2 1 2 3"]
        mesh = parse_gmsh_text(
            make_msh(BASE_NODES, elements), unit="m")
        self.assertEqual(mesh.groups.edges, {"1": ((1, 2),)})
        self.assertEqual(mesh.groups.cells, {"2": (1,)})

    def test_constant_nonzero_z_and_crlf_blank_lines(self):
        text = make_msh(
            ["1 0 0 2.5", "2 1 0 2.5", "3 0 1 2.5"],
            ["1 2 0 1 2 3"]).replace("\n", "\r\n")
        text = "\r\n" + text.replace("$Nodes\r\n", "$Nodes\r\n")
        mesh = parse_gmsh_text(text, unit="m")
        self.assertEqual(mesh.nodes[2].y_m, 1.0)

    def test_units_explicit_required(self):
        text = base_msh()
        for unit in (None, "", "cm", "MM", "M", 1):
            with self.subTest(unit=unit):
                with self.assertRaises(UnitError):
                    parse_gmsh_text(text, unit=unit)
        with self.assertRaises(TypeError):
            parse_gmsh_text(text)

    def test_invalid_format_sections_and_syntax(self):
        good = base_msh()
        cases = {
            "version 4.1": good.replace("2.2 0 8", "4.1 0 8"),
            "binary": good.replace("2.2 0 8", "2.2 1 8"),
            "data size": good.replace("2.2 0 8", "2.2 0 4"),
            "extra field": good.replace("2.2 0 8", "2.2 0 8 extra"),
            "missing format": good.replace(
                "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n", ""),
            "missing nodes": good.replace("$Nodes\n3\n1 0 0 0\n"
                                          "2 1 0 0\n3 0 1 0\n$EndNodes\n", ""),
            "missing elements": good.replace(
                "$Elements\n1\n1 2 0 1 2 3\n$EndElements\n", ""),
            "duplicate section": good + "$MeshFormat\n2.2 0 8\n"
                                          "$EndMeshFormat\n",
            "missing end": good.replace("$EndElements\n", ""),
            "unexpected line": "bonjour\n" + good,
            "unsupported periodic": good + "$Periodic\n0\n$EndPeriodic\n",
            "unsupported data": good + "$NodeData\n0\n$EndNodeData\n",
            "blank in nodes": good.replace("3\n1 0 0 0\n",
                                           "3\n\n1 0 0 0\n"),
            "bom": "\ufeff" + good,
            "nul": good.replace("1 0 0 0", "1 0\x000 0"),
            "isolated cr": good.replace("\n", "\r", 1),
            "section spaces": good.replace("$Nodes", " $Nodes"),
            "bad section name": good.replace("$Nodes", "$No-des"),
        }
        for label, text in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(GmshError):
                    parse_gmsh_text(text, unit="m")
        with self.assertRaises(GmshError):
            parse_gmsh_text(base_msh(format_line="2.2 0 8\nextra"), unit="m")

    def test_invalid_nodes(self):
        cases = {
            "count": make_msh(BASE_NODES, BASE_ELEMENTS).replace(
                "$Nodes\n3\n", "$Nodes\n4\n"),
            "zero count": make_msh([], BASE_ELEMENTS),
            "malformed short": make_msh(["1 0 0"], BASE_ELEMENTS),
            "malformed long": make_msh(["1 0 0 0 9"], BASE_ELEMENTS),
            "id zero": make_msh(["0 0 0 0", *BASE_NODES[1:]],
                                BASE_ELEMENTS),
            "id negative": make_msh(["-1 0 0 0", *BASE_NODES[1:]],
                                    BASE_ELEMENTS),
            "id duplicate": make_msh(["1 0 0 0", "1 1 0 0", "3 0 1 0"],
                                     BASE_ELEMENTS),
            "nan": make_msh(["1 nan 0 0", *BASE_NODES[1:]],
                            BASE_ELEMENTS),
            "inf": make_msh(["1 inf 0 0", *BASE_NODES[1:]],
                            BASE_ELEMENTS),
            "text": make_msh(["1 x 0 0", *BASE_NODES[1:]],
                             BASE_ELEMENTS),
            "subnormal": make_msh(["1 1e-320 0 0", *BASE_NODES[1:]],
                                  BASE_ELEMENTS),
            "nonplanar": make_msh(
                ["1 0 0 0", "2 1 0 0.5", "3 0 1 0"], BASE_ELEMENTS),
        }
        for label, text in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(GmshError):
                    parse_gmsh_text(text, unit="m")

    def test_invalid_elements_and_types(self):
        def with_elements(elements, nodes=BASE_NODES, names=None):
            return make_msh(nodes, elements, names)

        cases = {
            "count": with_elements(["1 2 0 1 2 3"]).replace(
                "$Elements\n1\n", "$Elements\n2\n"),
            "empty": with_elements([]),
            "no triangle": with_elements(["1 1 0 1 2"]),
            "quad": with_elements(["1 3 0 1 2 3 4"]),
            "tetra": with_elements(["1 4 0 1 2 3 4"]),
            "quadratic line": with_elements(["1 8 0 1 2 3"]),
            "quadratic triangle": with_elements(["1 9 0 1 2 3 4 5 6"]),
            "id zero": with_elements(["0 2 0 1 2 3"]),
            "id duplicate": with_elements(["1 2 0 1 2 3", "1 2 0 1 2 3"]),
            "short line": with_elements(["1 2 0 1 2"]),
            "extra field": with_elements(["1 2 0 1 2 3 4"]),
            "negative tag": with_elements(["1 2 1 -1 1 2 3"]),
            "unknown node": with_elements(["1 2 0 1 2 9"]),
            "repeated triangle node": with_elements(["1 2 0 1 2 2"]),
            "repeated line node": with_elements(
                ["1 1 0 1 1", "2 2 0 1 2 3"]),
            "edge not in triangle": with_elements(
                ["1 1 0 1 4", "2 2 0 1 2 3"],
                nodes=[*BASE_NODES, "4 2 2 0"]),
            "truncated tag count": with_elements(["1 2 3 1 1 2 3"]),
        }
        for label, text in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(GmshError):
                    parse_gmsh_text(text, unit="m")

    def test_invalid_connectivity_and_physical_groups(self):
        # Triangle dégénéré, répété, nœud orphelin.
        cases = {
            "collinear": make_msh(
                ["1 0 0 0", "2 1 0 0", "3 2 0 0"],
                ["1 2 0 1 2 3"]),
            "degenerate ratio": make_msh(
                ["1 0 0 0", "2 1 0 0", "3 0 1e-11 0"],
                ["1 2 0 1 2 3"]),
            "duplicate triangle": make_msh(
                ["1 0 0 0", "2 1 0 0", "3 0 1 0", "4 1 1 0"],
                ["1 2 0 1 2 3", "2 2 0 1 3 2"]),
            "orphan node": make_msh(
                ["1 0 0 0", "2 1 0 0", "3 0 1 0", "4 2 2 0"],
                ["1 2 0 1 2 3"]),
        }
        for label, text in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(GmshError):
                    parse_gmsh_text(text, unit="m")

        names_cases = {
            "bad header": make_msh(
                BASE_NODES, BASE_ELEMENTS,
                ['2 1 "body"']).replace("$PhysicalNames\n1\n",
                                        "$PhysicalNames\n2\n"),
            "malformed": make_msh(BASE_NODES, BASE_ELEMENTS,
                                  ["2 1 body"]),
            "empty name": make_msh(BASE_NODES, BASE_ELEMENTS, ['2 1 ""']),
            "zero tag": make_msh(BASE_NODES, BASE_ELEMENTS,
                                 ['2 0 "body"']),
            "dimension": make_msh(BASE_NODES, BASE_ELEMENTS,
                                  ['4 1 "body"']),
            "duplicate key": make_msh(
                BASE_NODES, BASE_ELEMENTS,
                ['2 1 "body"', '2 1 "other"']),
            "duplicate name": make_msh(
                BASE_NODES, BASE_ELEMENTS,
                ['2 1 "body"', '2 2 "body"']),
            "name across dims": make_msh(
                BASE_NODES,
                ["1 1 1 1 1 2", "2 2 1 1 1 2 3"],
                ['1 1 "same"', '2 1 "same"']),
            "ambiguous tags": make_msh(
                BASE_NODES,
                ["1 2 1 1 1 2 3", "2 2 1 2 1 2 3"],
                ['2 1 "same"', '2 2 "same"']),
            "point orphan": make_msh(
                ["1 0 0 0", "2 1 0 0", "3 0 1 0", "4 2 2 0"],
                ["1 2 0 1 2 3", "2 15 1 1 4"]),
        }
        for label, text in names_cases.items():
            with self.subTest(label=label):
                with self.assertRaises(GmshError):
                    parse_gmsh_text(text, unit="m")

    def test_numeric_underflow_exact_zero_and_mm_conversion(self):
        def triangle(node_line):
            return make_msh(
                ["1 0 0 0", node_line, "3 0 1 0"], ["1 2 0 1 2 3"])

        for token in ("1e-400", "-1e-400", "1e-320", "1e-308"):
            with self.subTest(nonzero_underflow_or_subnormal=token):
                with self.assertRaises(GmshError) as caught:
                    parse_gmsh_text(
                        triangle(f"2 1 {token} 0"), unit="m")
                self.assertIn("plage normale f64", str(caught.exception))
        for token in ("0", "0.0", "-0.0", "0e-400", "-0.000e500"):
            with self.subTest(exact_zero=token):
                mesh = parse_gmsh_text(
                    triangle(f"2 1 {token} 0"), unit="m")
                self.assertEqual(mesh.nodes[1].y_m, 0.0)
                self.assertEqual(
                    math.copysign(1.0, mesh.nodes[1].y_m), 1.0)
        for token in ("1e-305", "3e-308"):
            with self.subTest(mm_subnormal=token):
                with self.assertRaises(GmshError) as caught:
                    parse_gmsh_text(
                        triangle(f"2 {token} 0 0"), unit="mm")
                self.assertIn("converti", str(caught.exception))

    def test_unicode_digits_refused_in_gmsh_ascii(self):
        cases = {
            "x arabic": make_msh(
                ["1 0 0 0", "2 1 0 0", "3 ٥ 1 0"], BASE_ELEMENTS),
            "x fullwidth": make_msh(
                ["1 0 0 0", "2 1 0 0", "3 ０.５ 1 0"], BASE_ELEMENTS),
            "node id": make_msh(
                ["١ 0 0 0", *BASE_NODES[1:]], BASE_ELEMENTS),
            "count": make_msh(BASE_NODES, BASE_ELEMENTS).replace(
                "$Nodes\n3\n", "$Nodes\n３\n"),
            "physical dimension": make_msh(
                BASE_NODES, ["1 2 1 1 1 2 3"], ['２ 1 "body"']),
        }
        for label, text in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(GmshError):
                    parse_gmsh_text(text, unit="m")

    def test_unused_physical_name_refused_with_diagnostic(self):
        text = make_msh(
            BASE_NODES,
            ["1 1 1 6 1 2", "2 2 1 1 1 2 3"],
            ['1 5 "left"'])
        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(text, unit="m")
        message = str(caught.exception)
        self.assertIn("left", message)
        self.assertIn("aucun élément", message)

    def test_true_degenerate_threshold_and_ambiguity_diagnostics(self):
        def triangle(height):
            return make_msh(
                ["1 0 0 0", "2 1 0 0", f"3 0 {height!r} 0"],
                ["1 2 0 1 2 3"])

        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(triangle(1e-10), unit="m")
        self.assertIn("dégénéré", str(caught.exception))
        mesh = parse_gmsh_text(triangle(1.01e-10), unit="m")
        self.assertEqual(len(mesh.triangles), 1)
        with self.assertRaises(GmshError) as malformed:
            parse_gmsh_text(make_msh(
                ["1 0 0 0", "2 1 0 0", "3 0 1e-11"],
                ["1 2 0 1 2 3"]), unit="m")
        self.assertIn("nœud mal formé", str(malformed.exception))

    def test_physical_group_ambiguity_diagnostics(self):
        nodes4 = ["1 0 0 0", "2 1 0 0", "3 0 1 0", "4 1 1 0"]
        numeric_name = make_msh(
            nodes4,
            ["1 2 1 1 1 2 3", "2 2 1 2 2 4 3"],
            ['2 1 "2"'])
        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(numeric_name, unit="m")
        self.assertIn("ambigu", str(caught.exception))
        across_dims = make_msh(
            BASE_NODES,
            ["1 1 1 1 1 2", "2 2 1 1 1 2 3"])
        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(across_dims, unit="m")
        self.assertIn("dimension", str(caught.exception))
        duplicate_names = make_msh(
            BASE_NODES,
            ["1 2 1 1 1 2 3", "2 2 1 2 1 2 3"],
            ['2 1 "same"', '2 2 "same"'])
        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(duplicate_names, unit="m")
        self.assertIn("déjà utilisé", str(caught.exception))

    def test_surrogate_name_and_huge_integer_editor_errors(self):
        surrogate = make_msh(
            BASE_NODES, ["1 2 1 1 1 2 3"], ['2 1 "a\ud800b"'])
        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(surrogate, unit="m")
        self.assertIn("surrogate", str(caught.exception))
        huge_id = make_msh(
            ["1" * 5000 + " 0 0 0", *BASE_NODES[1:]], BASE_ELEMENTS)
        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(huge_id, unit="m")
        self.assertIsInstance(caught.exception, EditorError)
        self.assertIn("entier", str(caught.exception))
        huge_count = make_msh(BASE_NODES, BASE_ELEMENTS).replace(
            "$Nodes\n3\n", "$Nodes\n" + "1" * 5000 + "\n")
        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(huge_count, unit="m")
        self.assertIsInstance(caught.exception, EditorError)
        self.assertIn("entier", str(caught.exception))
        huge_tag = make_msh(
            BASE_NODES, ["1 2 1 " + "1" * 5000 + " 1 2 3"])
        with self.assertRaises(GmshError) as caught:
            parse_gmsh_text(huge_tag, unit="m")
        self.assertIsInstance(caught.exception, EditorError)

    def test_read_and_import_file_errors(self):
        temp = Path(tempfile.mkdtemp(prefix="catory-editor-gmsh-"))
        self.addCleanup(shutil.rmtree, temp, ignore_errors=True)
        with self.assertRaises(GmshError):
            read_gmsh(temp / "absent.msh", unit="m")
        binary = temp / "binary.msh"
        binary.write_bytes(b"\x00\x01\x02")
        with self.assertRaises(GmshError):
            read_gmsh(binary, unit="m")
        utf8 = temp / "latin1.msh"
        utf8.write_bytes(b"$MeshFormat\n2.2 0 8\n\xff")
        with self.assertRaises(GmshError):
            read_gmsh(utf8, unit="m")
        with self.assertRaises(UnitError):
            read_gmsh(EXAMPLE_MSH, unit="cm")


class ModelValidationAndRoundTripTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-editor-model-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_roundtrip_exact_deterministic_and_plane(self):
        model = EditorModel(
            [Node(1, 0.0, 0.0),
             Node(2, math.nextafter(1.0, 2.0), 1e-300),
             Node(3, 0.0, 1.0)],
            [Triangle(1, 1, 2, 3)],
            ElasticMaterial(1e300, 0.0),
            1e-300,
            constraints=[Constraint(3, "y", 0.0), Constraint(1, "x", -0.0)],
            forces=[NodalForce(2, "x", 1e-300),
                    NodalForce(2, "x", math.nextafter(1.0, 2.0))],
            groups=Groups(nodes={"a": (1, 2)},
                          edges={"b": ((1, 2),)},
                          cells={"c": (1,)}),
        )
        path = self.temp / "nested" / "model.json"
        plane_path = self.temp / "nested" / "model.txt"
        model.save(path)
        first_json = path.read_bytes()
        model.save(path)
        self.assertEqual(path.read_bytes(), first_json)
        model.write_plane(plane_path)
        reloaded = EditorModel.load(path)
        self.assertEqual(reloaded.to_dict(), model.to_dict())
        self.assertEqual(reloaded.to_json(), model.to_json())
        self.assertEqual(reloaded.to_plane_text(), model.to_plane_text())
        self.assertEqual(reloaded.to_json().encode("utf-8"), first_json)
        text = reloaded.to_plane_text()
        self.assertTrue(text.endswith("\n"))
        self.assertNotIn("\r", text)
        text.encode("ascii")
        # -0.0 normalisé en 0.0, contraintes triées.
        self.assertEqual(reloaded.constraints[0], Constraint(1, "x", 0.0))
        self.assertEqual(math.copysign(1.0, reloaded.forces[0].value_N),
                         math.copysign(1.0, 1e-300))
        self.assertFalse(any(p.name.endswith(".tmp")
                             for p in path.parent.iterdir()))

    def test_no_temporary_left_and_atomic_failure_preserves_target(self):
        model = sample_model()
        target = self.temp / "model.json"
        target.write_text("ancien\n", encoding="utf-8")
        with mock.patch.object(editor_model.os, "replace",
                               side_effect=OSError("panne disque")):
            with self.assertRaises(OutputError):
                model.save(target)
        self.assertEqual(target.read_text(encoding="utf-8"), "ancien\n")
        self.assertEqual(sorted(p.name for p in self.temp.iterdir()),
                         ["model.json"])
        plane = self.temp / "model.txt"
        plane.write_text("ancien\n", encoding="utf-8")
        with mock.patch.object(editor_model.os, "replace",
                               side_effect=OSError("panne disque")):
            with self.assertRaises(OutputError):
                model.write_plane(plane)
        self.assertEqual(plane.read_text(encoding="utf-8"), "ancien\n")
        self.assertEqual(sorted(p.name for p in self.temp.iterdir()),
                         ["model.json", "model.txt"])

    def test_validation_failure_does_not_touch_existing_target(self):
        model = sample_model()
        target = self.temp / "model.json"
        target.write_text("ancien\n", encoding="utf-8")
        model.thickness_m = -1.0
        with self.assertRaises(ModelError):
            model.save(target)
        self.assertEqual(target.read_text(encoding="utf-8"), "ancien\n")
        self.assertEqual(sorted(p.name for p in self.temp.iterdir()),
                         ["model.json"])
        with self.assertRaises(OutputError):
            sample_model().save(self.temp)

    def test_model_editing_methods_and_validation(self):
        model = EditorModel(
            [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0), Node(3, 0.0, 1.0)],
            [Triangle(1, 1, 2, 3)],
            ElasticMaterial(1e6, 0.25), 1.0)
        new_id = model.add_node(1.0, 1.0)
        self.assertEqual(new_id, 4)
        with self.assertRaises(ModelError):
            model.validate()  # nœud orphelin
        self.assertEqual(model.add_triangle(2, 4, 3), 2)
        model.validate()
        self.assertEqual(model.add_node(2.0, 0.0), 5)
        self.assertEqual(model.add_triangle(2, 5, 4), 3)
        model.validate()
        model.triangles.pop()  # retire le triangle 3 et son sommet 5
        model.nodes.pop()
        with self.assertRaises(ModelError):
            model.add_triangle(1, 2, 2)
        with self.assertRaises(ModelError):
            model.add_triangle(1, 2, 9)
        model.fix(2, "y", 0.0)
        model.fix(1, "x", 0.0)
        self.assertEqual([(c.node, c.axis) for c in model.constraints],
                         [(1, "x"), (2, "y")])
        with self.assertRaises(ModelError):
            model.fix(1, "x", 1.0)
        with self.assertRaises(ModelError):
            model.fix(1, "z", 0.0)
        with self.assertRaises(ModelError):
            model.fix(9, "x", 0.0)
        model.groups = Groups(nodes={"coin": (2,)},
                              edges={"droite": ((1, 2),)},
                              cells={"cell": (1,)})
        self.assertEqual(model.nodes_in_group("coin"), [2])
        self.assertEqual(model.nodes_in_group("droite"), [1, 2])
        self.assertEqual(model.nodes_in_group("cell"), [1, 2, 3])
        with self.assertRaises(ModelError):
            model.nodes_in_group("inconnu")
        model.fix_group("coin", "x", 0.5)
        self.assertIn(Constraint(2, "x", 0.5), model.constraints)
        model.force(2, "x", 10.0)
        model.force(2, "x", -10.0)
        model.validate()
        model.set_material(2e6, 0.0)
        model.set_thickness(2.0)
        # Doublon de connectivité détecté à la validation complète.
        model.triangles.append(Triangle(3, 2, 1, 3))
        with self.assertRaises(ModelError):
            model.validate()
        model.triangles.pop()
        model.validate()
        with self.assertRaises(ModelError):
            model.set_material(0.0, 0.0)
        with self.assertRaises(ModelError):
            model.set_material(1.0, 0.5)
        with self.assertRaises(ModelError):
            model.set_material(1.0, -1.0)
        with self.assertRaises(ModelError):
            model.set_thickness(0.0)

    def test_load_and_from_dict_rejections(self):
        base = sample_model().to_dict()

        def mutated(change):
            data = copy.deepcopy(base)
            change(data)
            return data

        def expect(label, change):
            with self.subTest(label=label):
                with self.assertRaises(ModelError):
                    EditorModel.from_dict(mutated(change))

        with self.assertRaises(ModelError):
            EditorModel.from_dict([])
        expect("missing key", lambda d: d.pop("forces"))
        expect("extra key", lambda d: d.__setitem__("extra", 1))
        expect("format", lambda d: d.__setitem__("format", "autre"))
        expect("version 2", lambda d: d.__setitem__("version", 2))
        expect("version bool", lambda d: d.__setitem__("version", True))
        expect("version float", lambda d: d.__setitem__("version", 1.0))
        expect("units mm", lambda d: d["units"].__setitem__("length", "mm"))
        expect("units missing", lambda d: d["units"].pop("stress"))
        expect("nodes not list", lambda d: d.__setitem__("nodes", {}))
        expect("nodes empty", lambda d: d.__setitem__("nodes", []))
        expect("node keys", lambda d: d["nodes"][0].__setitem__("z", 0.0))
        expect("node id sequence",
               lambda d: d["nodes"][1].__setitem__("id", 5))
        expect("node id bool", lambda d: d["nodes"][0].__setitem__("id", True))
        expect("node bool coord",
               lambda d: d["nodes"][0].__setitem__("x_m", False))
        expect("node string coord",
               lambda d: d["nodes"][0].__setitem__("x_m", "0"))
        expect("node subnormal",
               lambda d: d["nodes"][1].__setitem__("x_m", 1e-320))
        expect("triangles not list",
               lambda d: d.__setitem__("triangles", {}))
        expect("triangles empty", lambda d: d.__setitem__("triangles", []))
        expect("triangle keys",
               lambda d: d["triangles"][0].__setitem__("a", 1))
        expect("triangle id sequence",
               lambda d: d["triangles"][0].__setitem__("id", 2))
        expect("triangle node count",
               lambda d: d["triangles"][0].__setitem__("nodes", [1, 2]))
        expect("triangle bool node",
               lambda d: d["triangles"][0].__setitem__("nodes", [1, 2, True]))
        expect("triangle unknown node",
               lambda d: d["triangles"][0].__setitem__("nodes", [1, 2, 9]))
        expect("triangle repeated node",
               lambda d: d["triangles"][0].__setitem__("nodes", [1, 2, 2]))
        expect("material keys",
               lambda d: d["material"].__setitem__("kind", "x"))
        expect("material E zero",
               lambda d: d["material"].__setitem__("E_Pa", 0.0))
        expect("material nu 0.5",
               lambda d: d["material"].__setitem__("nu", 0.5))
        expect("material nu -1",
               lambda d: d["material"].__setitem__("nu", -1.0))
        expect("material subnormal",
               lambda d: d["material"].__setitem__("E_Pa", 1e-320))
        expect("thickness zero",
               lambda d: d.__setitem__("thickness_m", 0.0))
        expect("thickness bool",
               lambda d: d.__setitem__("thickness_m", True))
        expect("constraints not list",
               lambda d: d.__setitem__("constraints", {}))
        expect("constraint keys",
               lambda d: d["constraints"][0].__setitem__("z", 0))
        expect("constraint axis",
               lambda d: d["constraints"][0].__setitem__("axis", "z"))
        expect("constraint unknown node",
               lambda d: d["constraints"][0].__setitem__("node", 9))
        expect("constraint duplicate", lambda d: d["constraints"].append(
            {"node": 1, "axis": "x", "value_m": 1.0}))
        expect("forces not list", lambda d: d.__setitem__("forces", {}))
        expect("force keys",
               lambda d: d["forces"][0].__setitem__("z", 0))
        expect("force axis",
               lambda d: d["forces"][0].__setitem__("axis", "z"))
        expect("force unknown node",
               lambda d: d["forces"][0].__setitem__("node", 9))
        expect("force overflow", lambda d: d["forces"].extend([
            {"node": 2, "axis": "x", "value_N": 1e308},
            {"node": 2, "axis": "x", "value_N": 1e308}]))
        expect("groups keys",
               lambda d: d.__setitem__("groups", {"nodes": {}}))
        expect("group collision", lambda d: d["groups"].__setitem__(
            "edges", {"coin": [[1, 2]]}))
        expect("group unknown node", lambda d: d["groups"].__setitem__(
            "nodes", {"x": [9]}))
        expect("group duplicate node", lambda d: d["groups"].__setitem__(
            "nodes", {"x": [1, 1]}))
        expect("group edge invalid", lambda d: d["groups"].__setitem__(
            "edges", {"x": [[1, 1]]}))
        expect("group edge absent", lambda d: d["groups"].__setitem__(
            "edges", {"x": [[1, 4]]}))
        expect("group cell unknown", lambda d: d["groups"].__setitem__(
            "cells", {"x": [2]}))
        expect("group empty", lambda d: d["groups"].__setitem__(
            "nodes", {"x": []}))
        expect("group name empty", lambda d: d["groups"].__setitem__(
            "nodes", {"": [1]}))
        # Connectivité invalide injectée dans un modèle initialement valide.
        expect("duplicate triangle", lambda d: d.__setitem__(
            "triangles", [
                {"id": 1, "nodes": [1, 2, 3]},
                {"id": 2, "nodes": [1, 3, 2]},
            ]))
        expect("degenerate triangle", lambda d: d["nodes"][2].__setitem__(
            "y_m", 0.0))
        expect("orphan node", lambda d: d["nodes"].append(
            {"id": 4, "x_m": 2.0, "y_m": 2.0}))

        # Rejets au niveau du texte JSON.
        good_text = sample_model().to_json()
        bad_texts = {
            "invalid json": "{",
            "duplicate key": good_text.replace(
                '"version": 1,', '"version": 1,\n  "version": 1,'),
            "nan token": good_text.replace('"nu": 0.3', '"nu": NaN'),
            "inf token": good_text.replace(
                '"thickness_m": 0.01', '"thickness_m": Infinity'),
            "overflow number": good_text.replace(
                '"thickness_m": 0.01', '"thickness_m": 1e400'),
            "bom": "\ufeff" + good_text,
            "top list": "[]",
        }
        for label, text in bad_texts.items():
            with self.subTest(label=label):
                with self.assertRaises(ModelError):
                    EditorModel.loads(text)

        path = self.temp / "absent.json"
        with self.assertRaises(ModelError):
            EditorModel.load(path)
        bad_utf8 = self.temp / "bad.json"
        bad_utf8.write_bytes(b"\xff\xfe")
        with self.assertRaises(ModelError):
            EditorModel.load(bad_utf8)

    def test_numeric_text_underflow_and_exact_zero(self):
        base = sample_model().to_json()
        for value in ("1e-400", "-1e-400", "1e-320", "1e-308"):
            with self.subTest(json_numeric=value):
                text = base.replace(
                    '"thickness_m": 0.01',
                    f'"thickness_m": {value}')
                with self.assertRaises(ModelError) as caught:
                    EditorModel.loads(text)
                self.assertIn("plage normale f64", str(caught.exception))
        for token in ("0.0", "-0.0", "0e-400"):
            with self.subTest(json_zero=token):
                text = base.replace(
                    '"x_m": 0.0', f'"x_m": {token}', 1)
                model = EditorModel.loads(text)
                self.assertEqual(model.nodes[0].x_m, 0.0)
                self.assertEqual(
                    math.copysign(1.0, model.nodes[0].x_m), 1.0)
        for value in ("1e-400", "-1e-400", "1e-320", "1e-308"):
            with self.subTest(cli_numeric=value):
                with self.assertRaises(EditorError):
                    editor_run._parse_number(value, "--nu")
        for token in ("0", "0.0", "-0.0", "0e-400"):
            self.assertEqual(editor_run._parse_number(token, "--nu"), 0.0)
        for value in ("０.３", "٥", "१२.५"):
            with self.subTest(unicode_numeric=value):
                with self.assertRaises(EditorError):
                    editor_run._parse_number(value, "--nu")

    def test_json_recursion_error_becomes_editor_error(self):
        with self.assertRaises(ModelError) as caught:
            EditorModel.loads("[" * 200000)
        self.assertIsInstance(caught.exception, EditorError)
        self.assertIsNot(caught.exception.__class__, RecursionError)
        self.assertIn("imbrication", str(caught.exception))

    def test_force_sum_exact_avoids_intermediate_overflow(self):
        def with_forces(values):
            model = sample_model()
            model.forces = [NodalForce(2, "x", value) for value in values]
            return model

        valid_cases = (
            [1e308, 1e308, -1e308, -1e308],
            [1e308, 1e308, -1e308, -1e307],
            [1e308, -1e308, 1e-300],
            [1.7976931348623157e308, -1.7976931348623157e308],
        )
        for values in valid_cases:
            with self.subTest(valid=values):
                model = with_forces(values)
                model.validate()
                self.assertIn("force 2 x", model.to_plane_text())
                self.assertEqual(
                    EditorModel.from_dict(model.to_dict()).forces,
                    model.forces)
        invalid_cases = (
            [1e308, 1e308],
            [1.7976931348623157e308, 1e308],
            [1.7976931348623157e308, 1e307],
        )
        for values in invalid_cases:
            with self.subTest(invalid=values):
                with self.assertRaises(ModelError):
                    with_forces(values).validate()

    def test_fix_group_atomic_and_reference_types(self):
        model = sample_model()
        model.groups = Groups(nodes={"g": (1, 2)})
        model.fix(2, "x", 0.0)
        before = list(model.constraints)
        with self.assertRaises(ModelError):
            model.fix_group("g", "x", 0.5)
        self.assertEqual(model.constraints, before)
        with self.assertRaises(ModelError):
            model.fix_group("g", "z", 0.0)
        self.assertEqual(model.constraints, before)
        with self.assertRaises(ModelError):
            model.fix_group("g", "y", True)
        self.assertEqual(model.constraints, before)
        model.groups = Groups(nodes={"temps": (2, 3)})
        model.fix_group("temps", "y", 0.25)
        self.assertEqual(
            [c for c in model.constraints if c.axis == "y"],
            [Constraint(2, "y", 0.25), Constraint(3, "y", 0.25)])

        builders = {
            "constraint float node":
                lambda m: setattr(m, "constraints",
                                  [Constraint(1.0, "x", 0.0)]),
            "constraint bool node":
                lambda m: setattr(m, "constraints",
                                  [Constraint(True, "x", 0.0)]),
            "force float node":
                lambda m: setattr(m, "forces",
                                  [NodalForce(1.0, "x", 1.0)]),
            "force bool node":
                lambda m: setattr(m, "forces",
                                  [NodalForce(True, "x", 1.0)]),
            "group float node":
                lambda m: setattr(m, "groups",
                                  Groups(nodes={"g": (1.0,)})),
            "group bool node":
                lambda m: setattr(m, "groups",
                                  Groups(nodes={"g": (True,)})),
            "group surrogate name":
                lambda m: setattr(m, "groups",
                                  Groups(nodes={"a\ud800b": (1,)})),
        }
        target = self.temp / "existing.json"
        for label, mutate in builders.items():
            with self.subTest(label=label):
                model = sample_model()
                mutate(model)
                with self.assertRaises(ModelError):
                    model.validate()
                with self.assertRaises(ModelError):
                    model.to_plane_text()
                target.write_text("ancien\n", encoding="utf-8")
                with self.assertRaises(ModelError):
                    model.save(target)
                self.assertEqual(
                    target.read_text(encoding="utf-8"), "ancien\n")

    def test_json_surrogate_name_and_huge_integer_errors(self):
        text = sample_model().to_json().replace(
            '"coin"', '"a\\ud800b"')
        with self.assertRaises(ModelError) as caught:
            EditorModel.loads(text)
        self.assertIsInstance(caught.exception, EditorError)
        huge = sample_model().to_json().replace(
            '"version": 1', '"version": ' + "1" * 5000)
        with self.assertRaises(ModelError) as caught:
            EditorModel.loads(huge)
        self.assertIsInstance(caught.exception, EditorError)

    def test_atomic_multi_write_rolls_back_on_second_failure(self):
        first = self.temp / "first.json"
        second = self.temp / "second.txt"
        first.write_text("ancien-a\n", encoding="utf-8")
        second.write_text("ancien-b\n", encoding="utf-8")
        real_replace = editor_model.os.replace

        def flaky(source, target):
            if Path(target) == second and str(source).endswith(".tmp"):
                raise OSError("panne simulée")
            return real_replace(source, target)

        with mock.patch.object(editor_model.os, "replace",
                               side_effect=flaky):
            with self.assertRaises(OutputError):
                editor_model._atomic_write_many(
                    [(first, b"nouveau-a\n"), (second, b"nouveau-b\n")],
                    OutputError)
        self.assertEqual(
            first.read_text(encoding="utf-8"), "ancien-a\n")
        self.assertEqual(
            second.read_text(encoding="utf-8"), "ancien-b\n")
        self.assertEqual(
            sorted(p.name for p in self.temp.iterdir()),
            ["first.json", "second.txt"])

        absent_a = self.temp / "absent-a.json"
        absent_b = self.temp / "absent-b.txt"

        def fail_second_absent(source, target):
            if Path(target) == absent_b and str(source).endswith(".tmp"):
                raise OSError("panne simulée")
            return real_replace(source, target)

        with mock.patch.object(editor_model.os, "replace",
                               side_effect=fail_second_absent):
            with self.assertRaises(OutputError):
                editor_model._atomic_write_many(
                    [(absent_a, b"a\n"), (absent_b, b"b\n")],
                    OutputError)
        self.assertFalse(absent_a.exists())
        self.assertFalse(absent_b.exists())
        self.assertEqual(
            sorted(p.name for p in self.temp.iterdir()),
            ["first.json", "second.txt"])

    def test_single_write_atomic_interrupt_preserves_target(self):
        target = self.temp / "single.json"
        for exc in (KeyboardInterrupt, MemoryError):
            with self.subTest(exc=exc.__name__):
                target.write_text("ancien\n", encoding="utf-8")

                def interrupt(source, destination):
                    if str(source).endswith(".tmp"):
                        raise exc()
                    raise AssertionError("remplacement inattendu")

                with mock.patch.object(
                        editor_model.os, "replace", side_effect=interrupt):
                    with self.assertRaises(exc):
                        editor_model._atomic_write_many(
                            [(target, b"nouveau\n")], OutputError)
                self.assertEqual(
                    target.read_text(encoding="utf-8"), "ancien\n")
                self.assertEqual(
                    sorted(p.name for p in self.temp.iterdir()),
                    ["single.json"])

    def test_multi_write_interrupt_restores_and_keeps_targets_visible(self):
        first = self.temp / "first.json"
        second = self.temp / "second.txt"
        real_replace = editor_model.os.replace
        for exc in (KeyboardInterrupt, MemoryError):
            with self.subTest(exc=exc.__name__):
                first.write_text("ancien-a\n", encoding="utf-8")
                second.write_text("ancien-b\n", encoding="utf-8")
                replacements = []

                def flaky(source, destination):
                    if str(destination).endswith(".bak"):
                        raise AssertionError("cible déplacée vers .bak")
                    self.assertTrue(first.exists())
                    self.assertTrue(second.exists())
                    if str(source).endswith(".tmp"):
                        replacements.append(Path(destination))
                        if len(replacements) == 2:
                            raise exc()
                    result = real_replace(source, destination)
                    self.assertTrue(first.exists())
                    self.assertTrue(second.exists())
                    return result

                with mock.patch.object(
                        editor_model.os, "replace", side_effect=flaky):
                    with self.assertRaises(exc):
                        editor_model._atomic_write_many(
                            [(first, b"nouveau-a\n"),
                             (second, b"nouveau-b\n")],
                            OutputError)
                self.assertEqual(
                    first.read_text(encoding="utf-8"), "ancien-a\n")
                self.assertEqual(
                    second.read_text(encoding="utf-8"), "ancien-b\n")
                self.assertEqual(
                    sorted(p.name for p in self.temp.iterdir()),
                    ["first.json", "second.txt"])

    def test_multi_write_interrupt_before_rename_preserves_old_files(self):
        real_replace = editor_model.os.replace
        for raise_index in (0, 1):
            with self.subTest(raise_index=raise_index):
                case_dir = Path(tempfile.mkdtemp(
                    prefix="before-rename-", dir=self.temp))
                first = case_dir / "first.json"
                second = case_dir / "second.txt"
                first.write_text("ancien-a\n", encoding="utf-8")
                second.write_text("ancien-b\n", encoding="utf-8")
                trigger = (first, second)[raise_index]

                def fail_before(source, destination):
                    if (str(source).endswith(".tmp")
                            and Path(destination) == trigger):
                        raise KeyboardInterrupt()
                    return real_replace(source, destination)

                with mock.patch.object(editor_model.os, "replace",
                                       side_effect=fail_before):
                    with self.assertRaises(KeyboardInterrupt):
                        editor_model._atomic_write_many(
                            [(first, b"nouveau-a\n"),
                             (second, b"nouveau-b\n")],
                            OutputError)
                self.assertEqual(
                    first.read_text(encoding="utf-8"), "ancien-a\n")
                self.assertEqual(
                    second.read_text(encoding="utf-8"), "ancien-b\n")
                self.assertEqual(
                    sorted(p.name for p in case_dir.iterdir()),
                    ["first.json", "second.txt"])

    def test_multi_write_interrupt_after_real_rename_restores_each_target(self):
        real_replace = editor_model.os.replace
        for raise_index in (0, 1):
            for old_first in (True, False):
                for old_second in (True, False):
                    with self.subTest(raise_index=raise_index,
                                      old=(old_first, old_second)):
                        case_dir = Path(tempfile.mkdtemp(
                            prefix="after-rename-", dir=self.temp))
                        first = case_dir / "first.json"
                        second = case_dir / "second.txt"
                        if old_first:
                            first.write_text("ancien-a\n", encoding="utf-8")
                        if old_second:
                            second.write_text("ancien-b\n", encoding="utf-8")
                        trigger = (first, second)[raise_index]

                        def interrupt_after(source, destination):
                            result = real_replace(source, destination)
                            if (str(source).endswith(".tmp")
                                    and Path(destination) == trigger):
                                raise KeyboardInterrupt()
                            return result

                        with mock.patch.object(editor_model.os, "replace",
                                               side_effect=interrupt_after):
                            with self.assertRaises(KeyboardInterrupt):
                                editor_model._atomic_write_many(
                                    [(first, b"nouveau-a\n"),
                                     (second, b"nouveau-b\n")],
                                    OutputError)
                        if old_first:
                            self.assertEqual(
                                first.read_text(encoding="utf-8"),
                                "ancien-a\n")
                        else:
                            self.assertFalse(first.exists())
                        if old_second:
                            self.assertEqual(
                                second.read_text(encoding="utf-8"),
                                "ancien-b\n")
                        else:
                            self.assertFalse(second.exists())
                        expected = []
                        if old_first:
                            expected.append("first.json")
                        if old_second:
                            expected.append("second.txt")
                        self.assertEqual(
                            sorted(p.name for p in case_dir.iterdir()),
                            sorted(expected))

    def test_multi_write_interrupt_after_rename_restore_failure_keeps_bak(self):
        real_replace = editor_model.os.replace
        for raise_index in (0, 1):
            with self.subTest(raise_index=raise_index):
                case_dir = Path(tempfile.mkdtemp(
                    prefix="restore-failure-", dir=self.temp))
                first = case_dir / "first.json"
                second = case_dir / "second.txt"
                first.write_text("ancien-a\n", encoding="utf-8")
                second.write_text("ancien-b\n", encoding="utf-8")
                trigger = (first, second)[raise_index]

                def interrupt_then_fail_restore(source, destination):
                    if str(source).endswith(".bak"):
                        raise OSError("restauration impossible")
                    result = real_replace(source, destination)
                    if (str(source).endswith(".tmp")
                            and Path(destination) == trigger):
                        raise KeyboardInterrupt()
                    return result

                with mock.patch.object(
                        editor_model.os, "replace",
                        side_effect=interrupt_then_fail_restore):
                    with self.assertRaises(KeyboardInterrupt) as caught:
                        editor_model._atomic_write_many(
                            [(first, b"nouveau-a\n"),
                             (second, b"nouveau-b\n")],
                            OutputError)
                notes = "\n".join(
                    getattr(caught.exception, "__notes__", ()))
                self.assertIn("récupération", notes)
                backups = sorted(
                    p for p in case_dir.iterdir() if p.name.endswith(".bak"))
                self.assertTrue(backups)
                for backup in backups:
                    self.assertIn(str(backup), notes)
                    self.assertIn(
                        backup.read_text(encoding="utf-8"),
                        {"ancien-a\n", "ancien-b\n"})
                self.assertFalse(any(
                    p.name.endswith(".tmp") for p in case_dir.iterdir()))

    def test_multi_write_restore_failure_keeps_bak_and_reports_path(self):
        real_replace = editor_model.os.replace
        for exc in (KeyboardInterrupt, MemoryError, OSError):
            with self.subTest(exc=exc.__name__):
                case_dir = self.temp / exc.__name__
                case_dir.mkdir()
                first = case_dir / "first.json"
                second = case_dir / "second.txt"
                first.write_text("ancien-a\n", encoding="utf-8")
                second.write_text("ancien-b\n", encoding="utf-8")

                def flaky(source, destination):
                    if str(source).endswith(".tmp") and \
                            Path(destination) == second:
                        if exc is OSError:
                            raise OSError("panne seconde")
                        raise exc()
                    if str(source).endswith(".bak"):
                        raise OSError("restauration impossible")
                    return real_replace(source, destination)

                with mock.patch.object(
                        editor_model.os, "replace", side_effect=flaky):
                    if exc is OSError:
                        with self.assertRaises(OutputError) as caught:
                            editor_model._atomic_write_many(
                                [(first, b"nouveau-a\n"),
                                 (second, b"nouveau-b\n")],
                                OutputError)
                        message = str(caught.exception)
                        self.assertIn("récupération", message)
                        self.assertIn(".bak", message)
                    else:
                        with self.assertRaises(exc) as caught:
                            editor_model._atomic_write_many(
                                [(first, b"nouveau-a\n"),
                                 (second, b"nouveau-b\n")],
                                OutputError)
                        notes = "\n".join(
                            getattr(caught.exception, "__notes__", ()))
                        self.assertIn("récupération", notes)
                        self.assertIn(".bak", notes)
                self.assertEqual(
                    first.read_text(encoding="utf-8"), "nouveau-a\n")
                self.assertEqual(
                    second.read_text(encoding="utf-8"), "ancien-b\n")
                names = sorted(p.name for p in case_dir.iterdir())
                backups = [name for name in names if name.endswith(".bak")]
                self.assertEqual(len(backups), 1)
                self.assertEqual(
                    (case_dir / backups[0]).read_text(encoding="utf-8"),
                    "ancien-a\n")
                self.assertFalse(any(name.endswith(".tmp") for name in names))

    def test_multi_write_interrupt_between_rename_and_flags_restores(self):
        for label, needle in (
                ("installed", "entry[3] = True"),
                ("temporary cleared", "entry[1] = None")):
            line = function_line(editor_model._atomic_write_many, needle, 1)
            for nth in (1, 2):
                with self.subTest(label=label, nth=nth):
                    case_dir = Path(tempfile.mkdtemp(
                        prefix="between-flags-", dir=self.temp))
                    first = case_dir / "first.json"
                    second = case_dir / "second.txt"
                    first.write_text("ancien-a\n", encoding="utf-8")
                    second.write_text("ancien-b\n", encoding="utf-8")
                    sys.settrace(interrupt_trace(
                        editor_model._atomic_write_many, line, nth))
                    try:
                        with self.assertRaises(KeyboardInterrupt):
                            editor_model._atomic_write_many(
                                [(first, b"nouveau-a\n"),
                                 (second, b"nouveau-b\n")],
                                OutputError)
                    finally:
                        sys.settrace(None)
                    self.assertEqual(
                        first.read_text(encoding="utf-8"), "ancien-a\n")
                    self.assertEqual(
                        second.read_text(encoding="utf-8"), "ancien-b\n")
                    self.assertEqual(
                        sorted(p.name for p in case_dir.iterdir()),
                        ["first.json", "second.txt"])

    def test_multi_write_second_interrupt_during_restore_preserves_bak(self):
        case_dir = Path(tempfile.mkdtemp(
            prefix="double-interrupt-", dir=self.temp))
        first = case_dir / "first.json"
        second = case_dir / "second.txt"
        first.write_text("ancien-a\n", encoding="utf-8")
        second.write_text("ancien-b\n", encoding="utf-8")
        real_replace = editor_model.os.replace

        def interrupt_twice(source, destination):
            if str(source).endswith(".tmp") and Path(destination) == second:
                raise KeyboardInterrupt()
            if str(source).endswith(".bak"):
                raise KeyboardInterrupt()
            return real_replace(source, destination)

        with mock.patch.object(
                editor_model.os, "replace", side_effect=interrupt_twice):
            with self.assertRaises(KeyboardInterrupt) as caught:
                editor_model._atomic_write_many(
                    [(first, b"nouveau-a\n"),
                     (second, b"nouveau-b\n")],
                    OutputError)
        notes = "\n".join(getattr(caught.exception, "__notes__", ()))
        backups = sorted(
            p for p in case_dir.iterdir() if p.name.endswith(".bak"))
        self.assertEqual(len(backups), 1)
        self.assertIn("récupération", notes)
        self.assertIn(str(backups[0]), notes)
        self.assertEqual(
            backups[0].read_text(encoding="utf-8"), "ancien-a\n")
        self.assertEqual(first.read_text(encoding="utf-8"), "nouveau-a\n")
        self.assertEqual(second.read_text(encoding="utf-8"), "ancien-b\n")
        self.assertFalse(any(
            p.name.endswith(".tmp") for p in case_dir.iterdir()))

    def test_multi_write_second_interrupt_before_backup_detach_notes_bak(self):
        case_dir = Path(tempfile.mkdtemp(
            prefix="double-interrupt-detach-", dir=self.temp))
        first = case_dir / "first.json"
        second = case_dir / "second.txt"
        first.write_text("ancien-a\n", encoding="utf-8")
        second.write_text("ancien-b\n", encoding="utf-8")
        real_replace = editor_model.os.replace

        def interrupt_on_second_tmp(source, destination):
            if str(source).endswith(".tmp") and Path(destination) == second:
                raise KeyboardInterrupt()
            return real_replace(source, destination)

        line = function_line(
            editor_model._atomic_write_many,
            "needed_backups[backup] = target", 1)
        with mock.patch.object(
                editor_model.os, "replace",
                side_effect=interrupt_on_second_tmp):
            sys.settrace(interrupt_trace(
                editor_model._atomic_write_many, line, 1))
            try:
                with self.assertRaises(KeyboardInterrupt) as caught:
                    editor_model._atomic_write_many(
                        [(first, b"nouveau-a\n"),
                         (second, b"nouveau-b\n")],
                        OutputError)
            finally:
                sys.settrace(None)
        notes = "\n".join(getattr(caught.exception, "__notes__", ()))
        backups = sorted(
            p for p in case_dir.iterdir() if p.name.endswith(".bak"))
        self.assertTrue(backups)
        self.assertIn("récupération", notes)
        for backup in backups:
            self.assertIn(str(backup), notes)
            self.assertIn(
                backup.read_text(encoding="utf-8"),
                {"ancien-a\n", "ancien-b\n"})
        self.assertEqual(first.read_text(encoding="utf-8"), "nouveau-a\n")
        self.assertEqual(second.read_text(encoding="utf-8"), "ancien-b\n")
        self.assertFalse(any(
            p.name.endswith(".tmp") for p in case_dir.iterdir()))

    def test_single_write_interrupt_cleans_tmp_or_keeps_new_target(self):
        target = self.temp / "single.json"
        fsync_line = function_line(
            editor_model._prepare_write, "os.fsync(handle.fileno())")
        target.write_text("ancien\n", encoding="utf-8")
        sys.settrace(interrupt_trace(
            editor_model._prepare_write, fsync_line))
        try:
            with self.assertRaises(KeyboardInterrupt):
                editor_model._atomic_write_many(
                    [(target, b"nouveau\n")], OutputError)
        finally:
            sys.settrace(None)
        self.assertEqual(target.read_text(encoding="utf-8"), "ancien\n")
        self.assertEqual(
            sorted(p.name for p in self.temp.iterdir()), ["single.json"])

        after_replace_line = function_line(
            editor_model._atomic_write, "temporary = None")
        target.write_text("ancien\n", encoding="utf-8")
        sys.settrace(interrupt_trace(
            editor_model._atomic_write, after_replace_line))
        try:
            with self.assertRaises(KeyboardInterrupt):
                editor_model._atomic_write_many(
                    [(target, b"nouveau\n")], OutputError)
        finally:
            sys.settrace(None)
        self.assertEqual(target.read_text(encoding="utf-8"), "nouveau\n")
        self.assertEqual(
            sorted(p.name for p in self.temp.iterdir()), ["single.json"])

    def test_sigterm_leaves_targets_present(self):
        first = self.temp / "sig-a.json"
        second = self.temp / "sig-b.txt"
        first.write_text("OLD A\n", encoding="utf-8")
        second.write_text("OLD B\n", encoding="utf-8")
        code = (
            "import os, signal\n"
            "from ui.editor import model as M, OutputError\n"
            "real = os.replace\n"
            "count = 0\n"
            "def flaky(source, destination):\n"
            "    global count\n"
            "    if str(source).endswith('.tmp'):\n"
            "        count += 1\n"
            "        if count == 2:\n"
            "            os.kill(os.getpid(), signal.SIGTERM)\n"
            "    return real(source, destination)\n"
            "M.os.replace = flaky\n"
            f"M._atomic_write_many([({str(first)!r}, b'NEW A\\n'), "
            f"({str(second)!r}, b'NEW B\\n')], OutputError)\n")
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, -signal.SIGTERM)
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())
        self.assertEqual(
            second.read_text(encoding="utf-8"), "OLD B\n")
        self.assertIn(
            first.read_text(encoding="utf-8"), {"OLD A\n", "NEW A\n"})

    def test_plane_text_exact_and_catory_agreement(self):
        model = EditorModel(
            [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0), Node(3, 0.0, 1.0)],
            [Triangle(1, 1, 2, 3)],
            ElasticMaterial(210e9, 0.3), 0.01,
            constraints=[Constraint(1, "x", 0.0),
                         Constraint(1, "y", 0.0),
                         Constraint(3, "x", 0.0)],
            forces=[NodalForce(2, "x", 21000.0),
                    NodalForce(3, "x", -0.5)],
            groups=Groups(edges={"bas": ((1, 2),)}),
        )
        expected = (
            "thickness 0.01\n"
            "material 210000000000.0 0.3\n"
            "node 1 0.0 0.0\n"
            "node 2 1.0 0.0\n"
            "node 3 0.0 1.0\n"
            "element 1 1 2 3\n"
            "fix 1 x 0.0\n"
            "fix 1 y 0.0\n"
            "fix 3 x 0.0\n"
            "force 2 x 21000.0\n"
            "force 3 x -0.5\n"
        )
        self.assertEqual(model.to_plane_text(), expected)
        plane_path = self.temp / "model.txt"
        model.write_plane(plane_path)
        self.assertEqual(plane_path.read_text(encoding="ascii"), expected)

        python_path = str(REPO_ROOT / "python")
        if python_path not in sys.path:
            sys.path.insert(0, python_path)
        import catory
        mesh = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
                           [(0, 1, 2)])
        reference = catory.PlaneModel(mesh, 210e9, 0.3, 0.01)
        reference.fix(0, ux=0.0, uy=0.0)
        reference.fix(2, ux=0.0)
        reference.force(1, fx=21000.0)
        reference.force(2, fx=-0.5)
        self.assertEqual(model.to_plane_text(), reference.to_text())


SERIES_MSH = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
4
1 1 "support"
1 2 "loaded"
2 3 "west"
2 4 "east"
$EndPhysicalNames
$Nodes
6
11 0 0 0
23 500 0 0
37 1000 0 0
44 0 200 0
53 500 200 0
68 1000 200 0
$EndNodes
$Elements
6
1 1 2 1 1 11 44
2 1 2 2 2 37 68
3 2 2 3 3 11 23 53
4 2 2 4 4 23 37 68
5 2 2 3 3 11 53 44
6 2 2 4 4 23 68 53
$EndElements
"""


def series_model(root):
    path = root / "series.msh"
    path.write_text(SERIES_MSH, encoding="ascii")
    model = import_gmsh(path, unit="mm", E_Pa=210e9, nu=0.3, thickness_m=0.01)
    model.fix_group("support", "x", 0.0)
    model.fix(1, "y", 0.0)
    model.add_pressure("p", "loaded", 21e6)
    return model


class CellGroupMaterialTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model = series_model(Path(directory.name))

    def assert_elements(self, model, cells, young=70e9, nu=0.1):
        lines = [line for line in model.to_plane_text().splitlines()
                 if line.startswith("material_element ")]
        self.assertEqual(lines, [f"material_element {i} {young!r} {nu!r}" for i in cells])

    def test_round_trips_edit_permutation_and_removal(self):
        model = self.model
        homogeneous = model.to_dict()
        west = model.assign_material("west", 70e9, 0.1)
        self.assertEqual(west, MaterialAssignment("west", ElasticMaterial(70e9, 0.1)))
        self.assertEqual(MATERIAL_FORMAT_VERSION, 3)
        expected = model.to_dict()
        self.assertEqual(expected["version"], 3)
        self.assertEqual(expected["pressures"], homogeneous["pressures"])
        self.assertEqual(len(expected["material_assignments"]), 1)
        self.assert_elements(model, (1, 3))
        for _ in range(2):
            model = EditorModel.loads(model.to_json())
            self.assertEqual(model.to_dict(), expected)
            self.assertEqual(model.material_assignments, [west])
            self.assert_elements(model, (1, 3))

        edited = model.assign_material("west", 100e9, 0.2)
        self.assertEqual(model.material_assignments, [edited])
        self.assert_elements(model, (1, 3), 100e9, 0.2)
        self.assertEqual(model.remove_material("west"), edited)
        east = model.assign_material("east", 70e9, 0.1)
        self.assert_elements(model, (2, 4))
        self.assertEqual(provenance._differences(self.model, model), "matériaux par groupe")
        self.assertEqual(model.remove_material("east"), east)
        self.assertEqual(model.to_dict()["version"], 2)
        self.assertEqual(model.to_dict(), homogeneous)
        self.assert_elements(model, ())
        model.remove_pressure("p")
        data = model.to_dict()
        self.assertEqual(data["version"], 1)
        self.assertNotIn("pressures", data)
        self.assertNotIn("material_assignments", data)
        self.assert_elements(model, ())

    def assert_atomic(self, operation, *args, message=".*"):
        before = self.model.to_json()
        with self.assertRaisesRegex(ModelError, message):
            operation(*args)
        self.assertEqual(self.model.to_json(), before)

    def test_group_identity_and_overlap(self):
        model = self.model
        west = model.assign_material("west", 70e9, 0.1)
        before = model.resolved_cell_materials()
        self.assertEqual(before, {1: west.material, 3: west.material})
        model.rename_group("west", "ouest")
        self.assertEqual(model.material_assignments, [MaterialAssignment("ouest", west.material)])
        self.assertEqual(model.resolved_cell_materials(), before)
        self.assert_atomic(model.remove_group, "ouest")
        model.add_cell_group("mixed", [3, 4])
        self.assert_atomic(model.assign_material, "mixed", 100e9, 0.2, message="ambiguë")
        model.assign_material("mixed", 70e9, 0.1)
        self.assert_elements(model, (1, 3, 4))
        self.assert_atomic(model.assign_material, "ouest", 100e9, 0.2, message="ambiguë")
        model.remove_material("ouest")
        self.assert_elements(model, (3, 4))

    def test_invalid_edits_are_atomic(self):
        model = self.model
        model.add_node_group("corner", [1])
        model.assign_material("west", 70e9, 0.1)
        for group in ("corner", "loaded", "missing"):
            with self.subTest(group=group):
                self.assert_atomic(model.assign_material, group, 70e9, 0.1)
        self.assert_atomic(model.remove_material, "east")
        for young, nu in ((0., 0.1), (-1., 0.1), (math.nan, 0.1),
                          (70e9, 0.5), (70e9, 0.6), (70e9, math.nan)):
            with self.subTest(young=young, nu=nu):
                self.assert_atomic(model.assign_material, "west", young, nu)

    def test_invalid_material_documents(self):
        model = self.model
        model.remove_pressure("p")
        model.assign_material("west", 70e9, 0.1)
        data = json.loads(model.to_json())
        self.assertEqual(data["version"], 3)
        self.assertEqual(data["pressures"], [])
        self.assertEqual(EditorModel.loads(model.to_json()).to_dict(), data)
        v1 = dict(data, version=1)
        del v1["pressures"]
        for name, invalid in (
                ("v1", v1), ("v2", dict(data, version=2)), ("v4", dict(data, version=4)),
                ("duplicate", dict(data, material_assignments=data["material_assignments"] * 2)),
                ("missing materials", {k: v for k, v in data.items() if k != "material_assignments"}),
                ("missing pressures", {k: v for k, v in data.items() if k != "pressures"})):
            with self.subTest(name=name), self.assertRaises(ModelError):
                EditorModel.loads(json.dumps(invalid))


class PersistentPressureTests(unittest.TestCase):
    @staticmethod
    def strip():
        model = PressureGroupTests.strip()
        model.fix_group("left", "x", 0.0)
        model.fix_group("bottom_left", "y", 0.0)
        return model

    def mixed(self):
        model = self.strip()
        model.add_pressure("p", "right", 21e6)
        for node in (2, 4):
            model.force(node, "x", 4200.0)
        return model

    def assert_state(self, model, pressure, point_load, resultant):
        points = ([] if point_load is None else
                  [NodalForce(i, "x", point_load) for i in (2, 4)])
        self.assertEqual(model.forces, points)
        data = model.to_dict()
        self.assertEqual(json.loads(model.to_json()), data)
        self.assertEqual(data["forces"], [
            {"node": f.node, "axis": f.axis, "value_N": f.value_N}
            for f in points])
        if pressure is None:
            self.assertEqual(model.pressures, [])
            self.assertEqual(data["version"], 1)
            self.assertNotIn("pressures", data)
        else:
            self.assertEqual(model.pressures, [EdgePressure("p", "right", pressure)])
            self.assertEqual(data["version"], 2)
            self.assertEqual(data["pressures"], [
                {"name": "p", "group": "right", "pressure_Pa": pressure}])
        resolved = model.resolved_forces()
        self.assertEqual({(f.node, f.axis) for f in resolved}, {(2, "x"), (4, "x")})
        for node in (2, 4):
            self.assertEqual(math.fsum(f.value_N for f in resolved if f.node == node),
                             resultant / 2)
        self.assertEqual(model.to_dict(), data)

    def test_original_edited_and_frozen(self):
        model = self.strip()
        self.assertEqual(model.add_pressure("p", "right", 21e6),
                         EdgePressure("p", "right", 21e6))
        self.assert_state(model, 21e6, None, -42000)
        self.assertEqual([line for line in model.to_plane_text().splitlines()
                          if line.startswith("force ")],
                         ["force 2 x -21000.0", "force 4 x -21000.0"])
        model.set_thickness(0.02)
        self.assert_state(model, 21e6, None, -84000)

        frozen = self.strip()
        frozen.pressure_group("right", 21e6)
        frozen = EditorModel.loads(frozen.to_json())
        frozen.set_thickness(0.02)
        self.assert_state(frozen, None, -21000, -42000)

    def test_mixed_round_trips_scaling_removal_and_reversal(self):
        from ui.editor.provenance import _differences
        from ui.editor.solve import scaled_loads

        model = self.mixed()
        saved = model.to_json()
        for _ in range(2):
            model = EditorModel.loads(model.to_json())
            plane = model.to_plane_text()
            self.assertEqual(model.to_plane_text(), plane)
            self.assertCountEqual(
                [line for line in plane.splitlines() if line.startswith("force ")],
                [f"force {i} x {value}" for i in (2, 4)
                 for value in (4200.0, -21000.0)])
            self.assertEqual(model.to_json(), saved)
            self.assert_state(model, 21e6, 4200, -33600)

        for thickness, total in ((0.01, -33600), (0.02, -75600)):
            model.set_thickness(thickness)
            _, forces = scaled_loads(model, factor=0.5)
            self.assertCountEqual(forces, [
                (node, "x", value) for node in (2, 4)
                for value in (2100.0, -10500.0 if thickness == 0.01 else -21000.0)])
            self.assert_state(model, 21e6, 4200, total)

        removed = EditorModel.loads(model.to_json())
        self.assertEqual(removed.remove_pressure("p"), EdgePressure("p", "right", 21e6))
        self.assert_state(removed, None, 4200, 8400)
        reversed_model = EditorModel.loads(model.to_json())
        self.assertEqual(reversed_model.set_pressure("p", -21e6),
                         EdgePressure("p", "right", -21e6))
        self.assert_state(reversed_model, -21e6, 4200, 92400)
        self.assertNotEqual(_differences(model, reversed_model), _differences(model, model))

    def assert_atomic(self, model, operation, *args, error=ModelError, **kwargs):
        before = copy.deepcopy(vars(model))
        with self.assertRaises(error):
            operation(*args, **kwargs)
        self.assertEqual(vars(model), before)

    def test_group_identity_and_removal(self):
        model = self.mixed()
        before = model.resolved_forces()
        model.rename_group("right", "bord_droit")
        self.assertEqual(model.pressures, [EdgePressure("p", "bord_droit", 21e6)])
        self.assertEqual(model.resolved_forces(), before)
        loaded = EditorModel.loads(model.to_json())
        self.assertEqual(loaded.to_dict(), model.to_dict())
        self.assert_atomic(loaded, loaded.remove_group, "bord_droit")
        loaded.remove_pressure("p")
        loaded.remove_group("bord_droit")
        self.assertNotIn("bord_droit", loaded.groups.edges)

    def test_invalid_edits_are_atomic(self):
        model = self.mixed()
        model.add_edge_group("diag", [(1, 4)])
        for name in ("", "p"):
            self.assert_atomic(model, model.add_pressure, name, "right", 1.0)
        for name in ("", "missing"):
            self.assert_atomic(model, model.set_pressure, name, 1.0)
            self.assert_atomic(model, model.remove_pressure, name)
        for group in ("bottom_left", "body", "missing", "diag"):
            with self.subTest(group=group):
                self.assert_atomic(model, model.add_pressure, "q", group, 1.0)
                self.assert_atomic(model, model.set_pressure, "p", 1.0, group=group)
        for operation, args in ((model.add_pressure, ("q", "right")),
                                (model.set_pressure, ("p",))):
            self.assert_atomic(model, operation, *args, 1.0, unit="MPa", error=UnitError)
            for value in (math.nan, math.inf, -math.inf, True, 1e-320, 1e-307):
                with self.subTest(operation=operation.__name__, value=value):
                    self.assert_atomic(model, operation, *args, value)
        model.set_thickness(100.0)
        self.assert_atomic(model, model.add_pressure, "q", "right", 1e308)
        self.assert_atomic(model, model.set_pressure, "p", 1e308)
        model.nodes[2] = Node(3, 0.5, 0.1)
        self.assert_atomic(model, model.add_pressure, "q", "right", 1.0)
        self.assert_atomic(model, model.set_pressure, "p", 1.0)

    def test_thickness_overflow_and_underflow_are_atomic(self):
        for pressure, thickness in ((21e6, 1e308), (0.01, sys.float_info.min)):
            with self.subTest(pressure=pressure):
                model = self.strip()
                model.add_pressure("p", "right", pressure)
                self.assert_atomic(model, model.set_thickness, thickness)
                self.assertEqual(model.thickness_m, 0.01)

    def test_strict_pressure_versions(self):
        self.assertEqual(editor_model.FORMAT_VERSION, 1)
        self.assertEqual(editor_model.PRESSURE_FORMAT_VERSION, 2)
        v1 = self.strip().to_dict()
        v2 = self.mixed().to_dict()
        pressure = v2["pressures"][0]
        for label, data in (
                ("v1 pressures", dict(v1, pressures=[])),
                ("v1 nonempty", dict(v2, version=1)),
                ("v2 missing", dict(v1, version=2)),
                ("duplicate", dict(v2, pressures=[pressure, pressure])),
                ("unknown field", dict(v2, pressures=[dict(pressure, extra=1)])),
                ("unknown key", dict(v2, extra=1)),
                ("v3", dict(v2, version=3))):
            with self.subTest(label=label), self.assertRaises(ModelError):
                EditorModel.loads(json.dumps(data))


class PressureGroupTests(unittest.TestCase):
    @staticmethod
    def oblique_model(*, clockwise=False, reverse_edges=False):
        nodes = ["1 0 0 0", "2 3 4 0", "3 2 6 0", "4 -2 3 0"]
        triangles = ("1 3 2", "1 4 3") if clockwise else ("1 2 3", "1 3 4")
        edges = ("2 1", "3 2") if reverse_edges else ("1 2", "2 3")
        elements = [
            f"1 2 0 {triangles[0]}", f"2 2 0 {triangles[1]}",
            f"3 1 1 5 {edges[0]}", f"4 1 1 5 {edges[1]}",
        ]
        mesh = parse_gmsh_text(
            make_msh(nodes, elements, ['1 5 "bord"']), unit="m")
        return mesh.to_model(210e9, 0.3, 1.0)

    @staticmethod
    def strip():
        return import_gmsh(
            EXAMPLE_MSH, unit="mm", E_Pa=210e9, nu=0.3, thickness_m=0.01)

    @staticmethod
    def balance(model):
        positions = {n.id: (n.x_m, n.y_m) for n in model.nodes}
        fx = fy = moment = 0.0
        for force in model.forces:
            x, y = positions[force.node]
            if force.axis == "x":
                fx += force.value_N
                moment -= y * force.value_N
            else:
                fy += force.value_N
                moment += x * force.value_N
        return fx, fy, moment

    def test_oblique_nodal_forces_resultant_and_moment(self):
        model = self.oblique_model()
        added = model.pressure_group("bord", 4.0)
        self.assertEqual(added, model.forces)
        self.assertCountEqual(added, [
            NodalForce(1, "x", -8.0), NodalForce(1, "y", 6.0),
            NodalForce(2, "x", -12.0), NodalForce(2, "y", 4.0),
            NodalForce(3, "x", -4.0), NodalForce(3, "y", -2.0),
        ])
        # L n_in vaut (-4, 3) puis (-2, -1), avec p t = 4.
        self.assertEqual(self.balance(model), (
            -16 - 8, 12 - 4,
            (1.5 * 12 - 2 * -16) + (2.5 * -4 - 5 * -8)))

    def test_gmsh_winding_and_edge_direction_preserve_order(self):
        expected = self.oblique_model().pressure_group("bord", 4.0)
        for clockwise in (False, True):
            for reverse in (False, True):
                with self.subTest(clockwise=clockwise, reverse=reverse):
                    model = self.oblique_model(
                        clockwise=clockwise, reverse_edges=reverse)
                    self.assertEqual(model.pressure_group("bord", 4.0), expected)
                    self.assertEqual(model.forces, expected)

    def test_closed_contour_equilibrium(self):
        model = self.oblique_model()
        model.add_edge_group("contour", [(1, 2), (2, 3), (3, 4), (4, 1)])
        self.assertTrue(model.pressure_group("contour", 4.0))
        self.assertEqual(self.balance(model), (0.0, 0.0, 0.0))

    def test_strip_compression_round_trip_and_plane(self):
        model = self.strip()
        model.fix_group("left", "x", 0.0)
        model.fix_group("bottom_left", "y", 0.0)
        expected = [NodalForce(i, "x", -21000.0) for i in (2, 4)]
        self.assertEqual(model.pressure_group("right", 21e6, unit="Pa"), expected)
        self.assertEqual(model.forces, expected)
        model.validate_ready_for_solve()
        loaded = EditorModel.loads(model.to_json())
        self.assertEqual(loaded.to_dict(), model.to_dict())
        loaded.validate_ready_for_solve()
        reference = self.strip()
        reference.fix_group("left", "x", 0.0)
        reference.fix_group("bottom_left", "y", 0.0)
        reference.force(2, "x", -21000.0)
        reference.force(4, "x", -21000.0)
        self.assertEqual(loaded.to_plane_text(), reference.to_plane_text())
        for zero in (0.0, -0.0):
            self.assertEqual(model.pressure_group("right", zero), [])
            self.assertEqual(model.forces, expected)

    def test_negative_pressure_matches_edge_traction(self):
        model = self.strip()
        expected = [NodalForce(i, "x", 21000.0) for i in (2, 4)]
        self.assertEqual(model.pressure_group("right", -21e6), expected)
        model.force_group("right", "x", 42000.0, mode="edge_traction")
        self.assertEqual(model.forces, expected + expected)

    def assert_rejected(self, model, name, pressure, *, unit="Pa",
                        error=ModelError, pattern=""):
        before = copy.deepcopy(model.forces)
        self.assertTrue(before)
        with self.assertRaisesRegex(error, pattern):
            model.pressure_group(name, pressure, unit=unit)
        self.assertEqual(model.forces, before)

    def test_units_groups_and_internal_edges_are_atomic(self):
        model = self.strip()
        model.force(1, "y", 17.0)
        for unit in ("MPa", "kPa", "bar", None, "", "Pa "):
            with self.subTest(unit=unit):
                self.assert_rejected(model, "right", 21e6, unit=unit,
                                     error=UnitError)
        for name in ("bottom_left", "body", "inconnu"):
            with self.subTest(name=name):
                self.assert_rejected(model, name, 21e6)
        model.add_edge_group("diag", [(1, 4)])
        model.add_edge_group("mixte", [(1, 2), (1, 4)])
        for name in ("diag", "mixte"):
            for pressure in (21e6, 0.0):
                with self.subTest(name=name, pressure=pressure):
                    self.assert_rejected(model, name, pressure, pattern="interne")

    def test_invalid_geometry_is_atomic_even_at_zero_pressure(self):
        model = self.strip()
        model.force(1, "y", 17.0)
        for y in (0.05, 0.1):
            model.nodes[2] = Node(3, 0.5, y)
            for pressure in (21e6, -0.0):
                with self.subTest(y=y, pressure=pressure):
                    self.assert_rejected(model, "right", pressure)

    def test_invalid_values_and_underflow_are_atomic(self):
        model = self.strip()
        model.force(1, "y", 17.0)
        for pressure in (math.nan, math.inf, -math.inf, True, 1e-320, 1e-307):
            with self.subTest(pressure=pressure):
                self.assert_rejected(model, "right", pressure)

    def test_nodal_and_combined_overflow_are_atomic(self):
        model = self.oblique_model()
        model.force(1, "y", 17.0)
        self.assert_rejected(model, "bord", 1e308)
        # Au nœud 2, -1.2e308 est représentable, sa somme avec -1e308 non.
        model.force(2, "x", -1e308)
        self.assert_rejected(model, "bord", 4e307)

    def test_rotated_cavity_subdivided_edges_and_virtual_dilation_work(self):
        # Cavité carrée tournée (mm), bord intérieur subdivisé au quart (5->9->6),
        # arêtes de sens mixtes. p = +2 MPa, t = 0,01 m -> p*t = 20 N/mm.
        cavity_msh = make_msh(
            [
                "1 40 200 0", "2 400 80 0", "3 520 440 0", "4 160 560 0",
                "5 200 280 0", "6 320 240 0", "7 360 360 0", "8 240 400 0",
                "9 230 270 0",
            ],
            [
                "1 1 2 1 1 9 5", "2 1 2 1 2 9 6", "3 1 2 1 3 7 6",
                "4 1 2 2 4 7 8", "5 1 2 2 5 5 8",
                "6 2 2 3 6 1 2 9", "7 2 2 3 6 1 9 5", "8 2 2 3 6 2 6 9",
                "9 2 2 3 6 2 3 7", "10 2 2 3 6 2 7 6", "11 2 2 3 6 3 4 8",
                "12 2 2 3 6 3 8 7", "13 2 2 3 6 4 1 5", "14 2 2 3 6 4 5 8",
            ],
            physical_names=['1 1 "pressure"', '1 2 "remaining"', '2 3 "solid"'],
        )
        mesh = parse_gmsh_text(cavity_msh, unit="mm")
        model = mesh.to_model(210e9, 0.3, 0.01)
        model.pressure_group("pressure", 2e6, unit="Pa")

        by_node = {node.id: [0.0, 0.0] for node in model.nodes}
        for item in model.forces:
            by_node[item.node][0 if item.axis == "x" else 1] += item.value_N
        expected_open = {
            5: (-100.0, -300.0),
            9: (-400.0, -1200.0),
            6: (900.0, -1300.0),
            7: (1200.0, -400.0),
            8: (0.0, 0.0),
        }
        for node_id, (ex, ey) in expected_open.items():
            self.assertAlmostEqual(by_node[node_id][0], ex, delta=1e-11)
            self.assertAlmostEqual(by_node[node_id][1], ey, delta=1e-11)
        rx = sum(v[0] for v in by_node.values())
        ry = sum(v[1] for v in by_node.values())
        mz = sum(
            node.x_m * by_node[node.id][1] - node.y_m * by_node[node.id][0]
            for node in model.nodes)
        self.assertAlmostEqual(rx, 1600.0, delta=1e-10)
        self.assertAlmostEqual(ry, -3200.0, delta=1e-10)
        self.assertAlmostEqual(mz, -1408.0, delta=1e-10)

        # Contour fermé (pressure + remaining) : résultante et moment nuls, mais
        # travail virtuel de dilatation +0,1 % = +0,64 J (2 * p * t * A * 0,001,
        # A = 0,016 m²), qui change de signe (-0,64 J) sur inversion des normales.
        model.pressure_group("remaining", 2e6, unit="Pa")
        by_node_closed = {node.id: [0.0, 0.0] for node in model.nodes}
        for item in model.forces:
            by_node_closed[item.node][0 if item.axis == "x" else 1] += item.value_N
        self.assertAlmostEqual(
            sum(v[0] for v in by_node_closed.values()), 0.0, delta=1e-10)
        self.assertAlmostEqual(
            sum(v[1] for v in by_node_closed.values()), 0.0, delta=1e-10)
        self.assertAlmostEqual(
            sum(node.x_m * by_node_closed[node.id][1]
                - node.y_m * by_node_closed[node.id][0]
                for node in model.nodes),
            0.0, delta=1e-10)
        work_inward = sum(
            0.001 * (node.x_m * by_node_closed[node.id][0]
                     + node.y_m * by_node_closed[node.id][1])
            for node in model.nodes)
        self.assertAlmostEqual(work_inward, 0.64, delta=1e-12)

        inverted = mesh.to_model(210e9, 0.3, 0.01)
        inverted.pressure_group("pressure", -2e6, unit="Pa")
        inverted.pressure_group("remaining", -2e6, unit="Pa")
        work_outward = sum(
            0.001 * (node.x_m * (item.value_N if item.axis == "x" else 0.0)
                     + node.y_m * (item.value_N if item.axis == "y" else 0.0))
            for item in inverted.forces
            for node in (inverted.nodes[item.node - 1],))
        self.assertAlmostEqual(work_outward, -0.64, delta=1e-12)


class EditorApiTests(unittest.TestCase):
    def test_force_group_modes_and_atomicity(self):
        model = nonuniform_model()
        model.force_group("gauche", "y", -300.0)
        self.assertEqual(
            [(f.node, f.axis, f.value_N) for f in model.forces],
            [(1, "y", -300.0), (2, "y", -300.0), (3, "y", -300.0)])
        model.force_group("gauche", "x", 120.0, mode="total_uniform")
        self.assertEqual(
            [(f.node, f.axis, f.value_N) for f in model.forces[3:]],
            [(1, "x", 40.0), (2, "x", 40.0), (3, "x", 40.0)])

        edge_model = nonuniform_model()
        edge_model.force_group("bord", "y", 10.0, mode="per_node")
        self.assertEqual(
            [(f.node, f.axis, f.value_N) for f in edge_model.forces],
            [(1, "y", 10.0), (2, "y", 10.0), (3, "y", 10.0)])

        # Bord non uniforme : arêtes de longueurs 1 et 3, résultante -4000 N.
        # Contributions par arête : -500 sur (1, 2), -1500 sur (2, 3).
        traction = nonuniform_model()
        traction.force_group(
            "bord", "y", -4000.0, mode="edge_traction")
        self.assertEqual(
            [(f.node, f.axis, f.value_N) for f in traction.forces],
            [(1, "y", -500.0), (2, "y", -2000.0), (3, "y", -1500.0)])
        self.assertEqual(
            math.fsum(f.value_N for f in traction.forces), -4000.0)

        zero = nonuniform_model()
        zero.force_group("bord", "y", 0.0, mode="edge_traction")
        self.assertEqual(
            [(f.node, f.axis, f.value_N) for f in zero.forces],
            [(1, "y", 0.0), (2, "y", 0.0), (3, "y", 0.0)])

        rejected = nonuniform_model()
        rejected.force(1, "y", 1e308)
        before = list(rejected.forces)
        cases = [
            lambda: rejected.force_group("absent", "y", 1.0),
            lambda: rejected.force_group(["gauche"], "y", 1.0),
            lambda: rejected.force_group(
                "gauche", "y", 1.0, mode="edge_traction"),
            lambda: rejected.force_group(
                "bande", "y", 1.0, mode="edge_traction"),
            lambda: rejected.force_group(
                "gauche", "y", 1.0, mode="inconnu"),
            lambda: rejected.force_group("gauche", "z", 1.0),
            lambda: rejected.force_group("gauche", "y", True),
            lambda: rejected.force_group("gauche", "y", "1"),
            lambda: rejected.force_group("gauche", "y", float("nan")),
            lambda: rejected.force_group("gauche", "y", float("inf")),
            lambda: rejected.force_group("gauche", "y", 1e-320),
            lambda: rejected.force_group(
                "gauche", "y", sys.float_info.min, mode="total_uniform"),
            lambda: rejected.force_group("gauche", "y", 1e308),
        ]
        for index, action in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(ModelError):
                    action()
                self.assertEqual(rejected.forces, before)

    def test_fix_and_force_removal_helpers(self):
        model = nonuniform_model()
        model.fix(1, "x", 0.0)
        model.fix(1, "y", 0.0)
        model.fix(2, "x", 0.0)
        model.fix(3, "x", 0.0)
        model.remove_fix(1, "x")
        self.assertEqual(
            [(c.node, c.axis) for c in model.constraints],
            [(1, "y"), (2, "x"), (3, "x")])
        with self.assertRaises(ModelError):
            model.remove_fix(1, "x")
        with self.assertRaises(ModelError):
            model.remove_fix(1, "z")
        with self.assertRaises(ModelError):
            model.remove_fix(99, "x")
        self.assertEqual(
            [(c.node, c.axis) for c in model.constraints],
            [(1, "y"), (2, "x"), (3, "x")])
        self.assertEqual(model.clear_group_fixes("bord", "x"), 2)
        self.assertEqual(
            [(c.node, c.axis) for c in model.constraints], [(1, "y")])
        model.fix(4, "x", 0.0)
        self.assertEqual(model.clear_group_fixes("bord"), 1)
        self.assertEqual(
            [(c.node, c.axis) for c in model.constraints], [(4, "x")])
        before_constraints = list(model.constraints)
        with self.assertRaises(ModelError):
            model.clear_group_fixes("absent")
        with self.assertRaises(ModelError):
            model.clear_group_fixes("gauche", "z")
        self.assertEqual(model.constraints, before_constraints)

        forces = nonuniform_model()
        for node, axis, value in (
                (1, "x", 1.0), (1, "x", 2.0), (1, "y", 3.0),
                (2, "y", 4.0), (3, "x", 5.0)):
            forces.force(node, axis, value)
        forces.remove_force(1)
        self.assertEqual(
            [(f.node, f.axis, f.value_N) for f in forces.forces],
            [(1, "x", 1.0), (1, "y", 3.0), (2, "y", 4.0), (3, "x", 5.0)])
        before_forces = list(forces.forces)
        for bad in (-1, 4, 99, True, 1.0, "0"):
            with self.subTest(bad=bad):
                with self.assertRaises(ModelError):
                    forces.remove_force(bad)
                self.assertEqual(forces.forces, before_forces)
        self.assertEqual(forces.clear_node_forces(1), 2)
        self.assertEqual(
            [(f.node, f.axis) for f in forces.forces], [(2, "y"), (3, "x")])
        self.assertEqual(forces.clear_node_forces(1), 0)
        with self.assertRaises(ModelError):
            forces.clear_node_forces(99)
        with self.assertRaises(ModelError):
            forces.clear_node_forces(2, "z")

        grouped = nonuniform_model()
        for node, axis, value in (
                (1, "x", 1.0), (1, "y", 2.0), (2, "y", 3.0),
                (4, "x", 4.0), (3, "x", 5.0)):
            grouped.force(node, axis, value)
        self.assertEqual(grouped.clear_group_forces("gauche", "y"), 2)
        self.assertEqual(
            [(f.node, f.axis) for f in grouped.forces],
            [(1, "x"), (4, "x"), (3, "x")])
        self.assertEqual(grouped.clear_group_forces("bord"), 2)
        self.assertEqual(
            [(f.node, f.axis) for f in grouped.forces], [(4, "x")])
        before_forces = list(grouped.forces)
        with self.assertRaises(ModelError):
            grouped.clear_group_forces("absent")
        with self.assertRaises(ModelError):
            grouped.clear_group_forces("gauche", "z")
        self.assertEqual(grouped.forces, before_forces)

    def test_group_crud_cross_dimension_and_json(self):
        model = nonuniform_model()
        model.add_node_group("ajout", [3, 1, 2])
        self.assertEqual(model.groups.nodes["ajout"], (1, 2, 3))
        model.add_edge_group("droite", [[6, 5], [5, 4]])
        self.assertEqual(model.groups.edges["droite"], ((4, 5), (5, 6)))
        model.add_cell_group("cellules", [4, 2])
        self.assertEqual(model.groups.cells["cellules"], (2, 4))
        loaded = EditorModel.loads(model.to_json())
        self.assertEqual(loaded.to_dict(), model.to_dict())
        self.assertEqual(loaded.to_json(), model.to_json())

        snapshot = model.to_dict()
        failures = [
            lambda: model.add_node_group("gauche", [1]),
            lambda: model.add_node_group("bord", [1]),
            lambda: model.add_node_group("cellules", [1]),
            lambda: model.add_node_group("vide", []),
            lambda: model.add_node_group("dbl", [1, 1]),
            lambda: model.add_node_group("hors", [99]),
            lambda: model.add_node_group("bool", [True]),
            lambda: model.add_node_group("", [1]),
            lambda: model.add_edge_group("ajout", [[4, 5]]),
            lambda: model.add_edge_group("e-vide", []),
            lambda: model.add_edge_group("e-dbl", [[4, 5], [5, 4]]),
            lambda: model.add_edge_group("e-boucle", [[4, 4]]),
            lambda: model.add_edge_group("e-abs", [[1, 6]]),
            lambda: model.add_edge_group("e-noeud", [[4, 99]]),
            lambda: model.add_edge_group("e-format", [[4, 5, 6]]),
            lambda: model.add_edge_group("e-bool", [[True, 5]]),
            lambda: model.add_cell_group("bande", [1]),
            lambda: model.add_cell_group("c-vide", []),
            lambda: model.add_cell_group("c-dbl", [1, 1]),
            lambda: model.add_cell_group("c-hors", [5]),
            lambda: model.add_cell_group("c-zero", [0]),
            lambda: model.add_cell_group("c-bool", [True]),
        ]
        for index, action in enumerate(failures):
            with self.subTest(failure=index):
                with self.assertRaises(ModelError):
                    action()
                self.assertEqual(model.to_dict(), snapshot)

        model.rename_group("ajout", "renomme")
        self.assertNotIn("ajout", model.groups.nodes)
        self.assertEqual(model.groups.nodes["renomme"], (1, 2, 3))
        model.rename_group("bord", "bord2")
        self.assertNotIn("bord", model.groups.edges)
        self.assertEqual(model.groups.edges["bord2"], ((1, 2), (2, 3)))
        snapshot = model.to_dict()
        rename_failures = [
            lambda: model.rename_group("absent", "x"),
            lambda: model.rename_group("renomme", "bord2"),
            lambda: model.rename_group("renomme", "cellules"),
            lambda: model.rename_group("renomme", "gauche"),
            lambda: model.rename_group("renomme", ""),
            lambda: model.rename_group("renomme", 123),
        ]
        for index, action in enumerate(rename_failures):
            with self.subTest(rename=index):
                with self.assertRaises(ModelError):
                    action()
                self.assertEqual(model.to_dict(), snapshot)

        model.remove_group("renomme")
        model.remove_group("bord2")
        model.remove_group("cellules")
        self.assertEqual(set(model.groups.nodes), {"gauche"})
        self.assertEqual(set(model.groups.edges), {"droite"})
        self.assertEqual(set(model.groups.cells), {"bande"})
        snapshot = model.to_dict()
        for name in ("renomme", "bord2", "cellules", "absent", ""):
            with self.subTest(remove=name):
                with self.assertRaises(ModelError):
                    model.remove_group(name)
                self.assertEqual(model.to_dict(), snapshot)
        model.validate()
        reloaded = EditorModel.loads(model.to_json())
        self.assertEqual(reloaded.to_dict(), model.to_dict())
        self.assertEqual(reloaded.to_json(), model.to_json())

    def test_json_roundtrip_repeated_forces_and_explicit_zeros(self):
        model = nonuniform_model()
        model.force(2, "y", 3.5)
        model.force(2, "y", -0.0)
        model.force(2, "y", 2.5)
        model.force(2, "y", 0.0)
        model.force(2, "y", -1.5)
        model.fix(1, "x", -0.0)
        data = model.to_dict()
        self.assertEqual(
            [(f["node"], f["axis"], f["value_N"]) for f in data["forces"]],
            [(2, "y", 3.5), (2, "y", 0.0), (2, "y", 2.5),
             (2, "y", 0.0), (2, "y", -1.5)])
        for f in data["forces"]:
            if f["value_N"] == 0.0:
                self.assertEqual(
                    math.copysign(1.0, f["value_N"]), 1.0)
        self.assertEqual(
            math.copysign(1.0, data["constraints"][0]["value_m"]), 1.0)
        text = model.to_json()
        reloaded = EditorModel.loads(text)
        self.assertEqual(reloaded.to_dict(), data)
        self.assertEqual(reloaded.to_json(), text)
        self.assertEqual(reloaded.forces, model.forces)
        self.assertEqual(len(reloaded.forces), 5)
        self.assertEqual(reloaded.to_plane_text().count("force 2 y "), 5)

    def test_explicit_unit_refusals_cm_in_and_json_units(self):
        for unit in ("cm", "in", "ft", "CM", "mm ", None, ""):
            with self.subTest(unit=unit):
                with self.assertRaises(UnitError):
                    read_gmsh(EXAMPLE_MSH, unit=unit)
                with self.assertRaises(UnitError):
                    import_gmsh(
                        EXAMPLE_MSH, unit=unit, E_Pa=1.0, nu=0.0,
                        thickness_m=1.0)
                with self.assertRaises(UnitError):
                    parse_gmsh_text(base_msh(), unit=unit)
        base = sample_model().to_dict()
        alterations = {
            "length cm": lambda d: d["units"].__setitem__("length", "cm"),
            "length mm": lambda d: d["units"].__setitem__("length", "mm"),
            "length in": lambda d: d["units"].__setitem__("length", "in"),
            "force kN": lambda d: d["units"].__setitem__("force", "kN"),
            "stress MPa": lambda d: d["units"].__setitem__("stress", "MPa"),
            "system imperial": lambda d: d["units"].__setitem__(
                "system", "imperial"),
            "extra unit": lambda d: d["units"].__setitem__("time", "s"),
            "missing length": lambda d: d["units"].pop("length"),
            "units list": lambda d: d.__setitem__("units", []),
        }
        for label, change in alterations.items():
            with self.subTest(label=label):
                data = copy.deepcopy(base)
                change(data)
                with self.assertRaises(ModelError) as caught:
                    EditorModel.from_dict(data)
                self.assertIn("unit", str(caught.exception))

    def test_validate_ready_for_solve_accepts_and_refuses_rigid_modes(self):
        model = nonuniform_model()
        model.fix(1, "x", 0.0)
        model.fix(1, "y", 0.0)
        model.fix(2, "x", 0.0)
        self.assertIs(model.validate_ready_for_solve(), model)

        model = nonuniform_model()
        model.fix(1, "x", 0.0)
        model.fix(1, "y", 0.0)
        with self.assertRaises(ModelError) as caught:
            model.validate_ready_for_solve()
        message = str(caught.exception)
        self.assertIn("3", message)
        self.assertIn("rigide", message.lower())

        model = nonuniform_model()
        for node in (1, 2, 3):
            model.fix(node, "x", 0.0)
        with self.assertRaises(ModelError) as caught:
            model.validate_ready_for_solve()
        message = str(caught.exception).lower()
        self.assertIn("rigide", message)
        self.assertIn("axe y", message)

        model = nonuniform_model()
        for node in (1, 2, 3):
            model.fix(node, "y", 0.0)
        with self.assertRaises(ModelError) as caught:
            model.validate_ready_for_solve()
        message = str(caught.exception).lower()
        self.assertIn("rigide", message)
        self.assertIn("axe x", message)

        model = nonuniform_model()
        model.constraints = [
            Constraint(1, "x", 0.0),
            Constraint(1, "x", 0.0),
            Constraint(1, "y", 0.0),
        ]
        with self.assertRaises(ModelError):
            model.validate_ready_for_solve()

    def test_imported_strip_free_rotation_after_reload(self):
        model = import_gmsh(
            EXAMPLE_MSH, unit="mm", E_Pa=210e9, nu=0.3, thickness_m=0.01)
        model.fix(1, "x", 0.0)
        model.fix(1, "y", 0.0)
        model.fix(2, "x", 0.0)
        reloaded = EditorModel.loads(model.to_json())
        self.assertEqual(reloaded.to_dict(), model.to_dict())
        with self.assertRaisesRegex(ModelError, "rotation"):
            reloaded.validate_ready_for_solve()
        reloaded.remove_fix(2, "x")
        reloaded.fix(2, "y", 0.0)
        reloaded_fixed = EditorModel.from_dict(reloaded.to_dict())
        self.assertIs(reloaded_fixed.validate_ready_for_solve(),
                      reloaded_fixed)

    def test_validate_ready_for_solve_disconnected_component_modes(self):
        def two_component_model():
            return EditorModel(
                [Node(1, 0.0, 0.0), Node(2, 0.0, 1.0), Node(3, 0.0, 4.0),
                 Node(4, 1.0, 0.0), Node(5, 1.0, 1.0), Node(6, 1.0, 4.0)],
                [Triangle(1, 1, 4, 2), Triangle(2, 3, 5, 6)],
                ElasticMaterial(210e9, 0.3),
                0.01,
            )

        # Composante 1 (nœuds 1, 2, 4) bloquée complètement ; composante 2
        # (nœuds 3, 5, 6) testée sur chaque mode rigide libre.
        cases = (
            ("translation x", [(3, "y"), (5, "y")]),
            ("translation y", [(3, "x"), (5, "x")]),
            ("rotation", [(3, "x"), (3, "y"), (6, "x")]),
        )
        for expected_mode, extra_fixes in cases:
            with self.subTest(mode=expected_mode):
                model = two_component_model()
                model.fix(1, "x", 0.0)
                model.fix(1, "y", 0.0)
                model.fix(2, "x", 0.0)
                for node_id, axis in extra_fixes:
                    model.fix(node_id, axis, 0.0)
                with self.assertRaises(ModelError) as caught:
                    model.validate_ready_for_solve()
                message = str(caught.exception)
                self.assertIn("composante du nœud 3", message)
                self.assertIn(expected_mode, message)

        ok = two_component_model()
        for node_id, axis in (
                (1, "x"), (1, "y"), (2, "x"),
                (3, "x"), (3, "y"), (5, "x")):
            ok.fix(node_id, axis, 0.0)
        self.assertIs(ok.validate_ready_for_solve(), ok)

    def test_validate_ready_for_solve_exhaustive_4096_oracle(self):
        def rank_three_exact(rows):
            matrix = [[Fraction(v) for v in row] for row in rows]
            rank = 0
            for col in range(3):
                pivot = None
                for row_index in range(rank, len(matrix)):
                    if matrix[row_index][col] != 0:
                        pivot = row_index
                        break
                if pivot is None:
                    continue
                matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
                scale = matrix[rank][col]
                matrix[rank] = [v / scale for v in matrix[rank]]
                for row_index in range(rank + 1, len(matrix)):
                    factor = matrix[row_index][col]
                    if factor != 0:
                        matrix[row_index] = [
                            matrix[row_index][j] - factor * matrix[rank][j]
                            for j in range(3)
                        ]
                rank += 1
            return rank == 3

        def rigid_row(node, axis):
            if axis == "x":
                return (1, 0, -node.y_m)
            return (0, 1, node.x_m)

        # 1) Maillage connexe nonuniform_model() : 12 DDL -> 4096 sous-ensembles.
        # Vérifie l'équivalence exacte avec le rang 3 et confirme que les 90
        # rotations libres (>= 3 DDL couvrant x et y) sont toutes refusées.
        base = nonuniform_model()
        by_id = {node.id: node for node in base.nodes}
        dofs = [(node.id, axis) for node in base.nodes for axis in ("x", "y")]
        free_rotation_count = 0
        for mask in range(1 << len(dofs)):
            selected = [dofs[i] for i in range(len(dofs)) if mask & (1 << i)]
            base.constraints = [
                Constraint(node_id, axis, 0.0) for node_id, axis in selected]
            expected_ok = rank_three_exact(
                [rigid_row(by_id[node_id], axis)
                 for node_id, axis in selected])
            axes = {axis for _, axis in selected}
            try:
                base.validate_ready_for_solve()
            except ModelError as error:
                actual_ok = False
                if len(selected) >= 3 and axes == {"x", "y"}:
                    self.assertIn("rotation", str(error))
                    free_rotation_count += 1
            else:
                actual_ok = True
            self.assertEqual(actual_ok, expected_ok, f"mask={mask}")
        self.assertEqual(free_rotation_count, 90)

        # 2) Maillage à deux composantes disjointes (6 nœuds, 2 triangles) :
        # 12 DDL -> 4096 sous-ensembles, rang 3 exigé sur chaque composante.
        split = EditorModel(
            list(base.nodes),
            [Triangle(1, 1, 4, 2), Triangle(2, 3, 5, 6)],
            base.material,
            base.thickness_m,
        )
        comp1 = {1, 2, 4}
        comp2 = {3, 5, 6}
        for mask in range(1 << len(dofs)):
            selected = [dofs[i] for i in range(len(dofs)) if mask & (1 << i)]
            split.constraints = [
                Constraint(node_id, axis, 0.0) for node_id, axis in selected]
            expected_ok = (
                rank_three_exact(
                    [rigid_row(by_id[n], a) for n, a in selected if n in comp1])
                and rank_three_exact(
                    [rigid_row(by_id[n], a) for n, a in selected if n in comp2])
            )
            try:
                split.validate_ready_for_solve()
            except ModelError:
                actual_ok = False
            else:
                actual_ok = True
            self.assertEqual(actual_ok, expected_ok, f"split mask={mask}")


class CantileverExampleTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-editor-cantilever-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_mesh_import_and_editing_equilibrium(self):
        mesh = read_gmsh(CANTILEVER_MSH, unit="mm")
        self.assertEqual(len(mesh.nodes), 27)
        self.assertEqual(len(mesh.triangles), 32)
        self.assertEqual(mesh.source_unit, "mm")
        self.assertEqual(mesh.groups.nodes, {})
        self.assertEqual(set(mesh.groups.edges), {"clamp", "tip_load"})
        self.assertEqual(mesh.groups.edges["clamp"], ((1, 2), (2, 3)))
        self.assertEqual(mesh.groups.edges["tip_load"], ((25, 26), (26, 27)))
        self.assertEqual(
            mesh.groups.cells, {"beam": tuple(range(1, 33))})
        xs = sorted({node.x_m for node in mesh.nodes})
        ys = sorted({node.y_m for node in mesh.nodes})
        self.assertEqual(len(xs), 9)
        self.assertEqual(len(ys), 3)
        self.assertAlmostEqual(xs[0], 0.0, places=15)
        self.assertAlmostEqual(xs[-1], 1.0, places=15)
        self.assertAlmostEqual(ys[0], 0.0, places=15)
        self.assertAlmostEqual(ys[-1], 0.2, places=15)
        self.assertEqual(
            len({(round(node.x_m, 12), round(node.y_m, 12))
                 for node in mesh.nodes}), 27)
        positions = {node.id: (node.x_m, node.y_m)
                     for node in mesh.nodes}
        for triangle in mesh.triangles:
            ax, ay = positions[triangle.n1]
            bx, by = positions[triangle.n2]
            cx, cy = positions[triangle.n3]
            cross = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            self.assertGreater(cross, 0.0)

        model = import_gmsh(
            CANTILEVER_MSH, unit="mm", E_Pa=210e9, nu=0.3,
            thickness_m=0.01)
        model.fix_group("clamp", "x", 0.0)
        model.fix_group("clamp", "y", 0.0)
        model.force_group(
            "tip_load", "y", -10000.0, mode="edge_traction")
        self.assertEqual(
            [(c.node, c.axis, c.value_m) for c in model.constraints],
            [(1, "x", 0.0), (1, "y", 0.0), (2, "x", 0.0),
             (2, "y", 0.0), (3, "x", 0.0), (3, "y", 0.0)])
        self.assertEqual(
            [(f.node, f.axis, f.value_N) for f in model.forces],
            [(25, "y", -2500.0), (26, "y", -5000.0), (27, "y", -2500.0)])
        self.assertEqual(
            math.fsum(f.value_N for f in model.forces), -10000.0)
        self.assertEqual(
            math.fsum(model.nodes[f.node - 1].x_m * f.value_N
                      for f in model.forces), -10000.0)
        self.assertIs(model.validate_ready_for_solve(), model)
        model_path = self.temp / "cantilever.json"
        plane_path = self.temp / "cantilever.plane.txt"
        model.save(model_path)
        model.write_plane(plane_path)
        reloaded = EditorModel.load(model_path)
        reloaded.validate_ready_for_solve()
        self.assertEqual(reloaded.to_dict(), model.to_dict())
        self.assertEqual(reloaded.to_plane_text(), model.to_plane_text())
        self.assertEqual(
            plane_path.read_text(encoding="ascii"), model.to_plane_text())
        plane_text = model.to_plane_text()
        self.assertIn("force 25 y -2500.0\n", plane_text)
        self.assertIn("force 26 y -5000.0\n", plane_text)
        self.assertIn("force 27 y -2500.0\n", plane_text)

    def test_example_script_variants_a_b(self):
        out = self.temp / "example"
        proc = subprocess.run(
            [sys.executable, str(CANTILEVER_SCRIPT), str(out)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        report = json.loads(proc.stdout)
        self.assertEqual(report["nodes"], 27)
        self.assertEqual(report["triangles"], 32)
        self.assertEqual(report["force_N"], -10000.0)
        inertia = 0.01 * 0.2 ** 3 / 12.0
        self.assertAlmostEqual(report["I_m4"], inertia, places=18)
        for key, E_Pa in (("a", 210e9), ("b", 70e9)):
            with self.subTest(variant=key):
                model_path = out / f"model-{key}.json"
                plane_path = out / f"model-{key}.plane.txt"
                self.assertTrue(model_path.is_file())
                self.assertTrue(plane_path.is_file())
                model = EditorModel.load(model_path)
                self.assertEqual(
                    model.material, ElasticMaterial(E_Pa, 0.3))
                self.assertEqual(model.thickness_m, 0.01)
                self.assertEqual(len(model.nodes), 27)
                self.assertEqual(len(model.triangles), 32)
                self.assertEqual(len(model.constraints), 6)
                self.assertEqual(
                    [(f.node, f.axis, f.value_N) for f in model.forces],
                    [(25, "y", -2500.0), (26, "y", -5000.0),
                     (27, "y", -2500.0)])
                model.validate_ready_for_solve()
                delta = abs(report["force_N"]) * 1.0 ** 3 / (
                    3.0 * E_Pa * inertia)
                variant = report["variants"][key]
                self.assertEqual(variant["E_Pa"], E_Pa)
                self.assertAlmostEqual(
                    variant["delta_eb_m"], delta, places=15)
                self.assertEqual(
                    plane_path.read_text(encoding="ascii"),
                    model.to_plane_text())
                self.assertEqual(
                    plane_path.read_bytes(),
                    model.to_plane_text().encode("ascii"))
        self.assertAlmostEqual(
            report["variants"]["b"]["delta_eb_m"],
            3.0 * report["variants"]["a"]["delta_eb_m"], places=15)
        a = EditorModel.load(out / "model-a.json").to_dict()
        b = EditorModel.load(out / "model-b.json").to_dict()
        self.assertEqual(a["nodes"], b["nodes"])
        self.assertEqual(a["triangles"], b["triangles"])
        self.assertEqual(a["constraints"], b["constraints"])
        self.assertEqual(a["forces"], b["forces"])
        self.assertEqual(a["groups"], b["groups"])
        self.assertNotEqual(a["material"], b["material"])
        plane_a = (out / "model-a.plane.txt").read_text(encoding="ascii")
        plane_b = (out / "model-b.plane.txt").read_text(encoding="ascii")
        self.assertIn("material 210000000000.0 0.3\n", plane_a)
        self.assertIn("material 70000000000.0 0.3\n", plane_b)

        first_model = (out / "model-a.json").read_bytes()
        first_plane = (out / "model-a.plane.txt").read_bytes()
        again = subprocess.run(
            [sys.executable, str(CANTILEVER_SCRIPT), str(out)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(again.stderr, "")
        self.assertEqual(again.stdout, proc.stdout)
        self.assertEqual((out / "model-a.json").read_bytes(), first_model)
        self.assertEqual((out / "model-a.plane.txt").read_bytes(), first_plane)

    def test_absolute_discrete_t3_reference_and_common_scale_error_witness(self):
        from ui.editor.examples.cantilever_2d import (
            DISCRETE_T3_REF_CLAMP_MOMENT_NM,
            DISCRETE_T3_REF_ENERGY_ALUMINUM_J,
            DISCRETE_T3_REF_ENERGY_STEEL_J,
            DISCRETE_T3_REF_MSH_SHA256,
            DISCRETE_T3_REF_PEAK_VM_PA,
            DISCRETE_T3_REF_TIP_UY_ALUMINUM_M,
            DISCRETE_T3_REF_TIP_UY_STEEL_M,
            compute_discrete_t3_reference,
            verify_cantilever_ab_results,
        )

        # Empreinte exacte du maillage figé associé à la référence discrète T3.
        self.assertEqual(
            hashlib.sha256(CANTILEVER_MSH.read_bytes()).hexdigest(),
            DISCRETE_T3_REF_MSH_SHA256)

        ref = compute_discrete_t3_reference(CANTILEVER_MSH)

        def format_from_ref(
            ref_case,
            *,
            disp_scale=1.0,
            stress_transform=None,
            moment_offset=0.0,
            disp_override=None,
            react_override=None,
            solve_line="SOLVE 52 1.6e-11",
            extra_tail=None,
            truncate_section=None,
        ):
            lines = ["CATORY-EDITOR-RESULT 1", f"NODES {len(ref_case['nodes'])}"]
            for x, y in ref_case["nodes"]:
                lines.append(f"{x!r} {y!r}")
            lines.append(f"CELLS {len(ref_case['cells'])}")
            for n1, n2, n3 in ref_case["cells"]:
                lines.append(f"{n1} {n2} {n3}")
            lines.append(solve_line)
            disps = [
                (ux * disp_scale, uy * disp_scale)
                for ux, uy in ref_case["disp"]
            ]
            if disp_override:
                for idx, val in disp_override.items():
                    disps[idx] = val
            lines.append(f"DISPLACEMENTS {len(disps)}")
            for ux, uy in disps:
                lines.append(f"{ux!r} {uy!r}")
            reacts = list(ref_case["react"])
            if moment_offset != 0.0:
                delta_rx = moment_offset / 0.2
                rx0, ry0 = reacts[0]
                rx2, ry2 = reacts[2]
                reacts[0] = (rx0 + delta_rx, ry0)
                reacts[2] = (rx2 - delta_rx, ry2)
            if react_override:
                for idx, val in react_override.items():
                    reacts[idx] = val
            if truncate_section == "REACTIONS":
                reacts = reacts[:3]
            lines.append(f"REACTIONS {len(reacts)}")
            for rx, ry in reacts:
                lines.append(f"{rx!r} {ry!r}")
            stresses = list(ref_case["stress"])
            if stress_transform is not None:
                stresses = stress_transform(stresses)
            if truncate_section == "STRESSES":
                stresses = []
            lines.append(f"STRESSES {len(stresses)}")
            for sx, sy, tau, vm in stresses:
                lines.append(f"{sx!r} {sy!r} {tau!r} {vm!r}")
            lines.append("END")
            if extra_tail:
                lines.append(extra_tail)
            return "\n".join(lines) + "\n"

        # 1. Référence discrète T3 exacte acceptée (déplacements, 32 cellules, énergie, moment).
        good_a = format_from_ref(ref["A"])
        good_b = format_from_ref(ref["B"])
        summary = verify_cantilever_ab_results(good_a, good_b, reference=ref)
        self.assertLess(summary["max_ratio_err"], 1e-14)
        self.assertLess(summary["max_dof_a_rel_err"], 1e-15)
        self.assertLess(summary["max_dof_b_rel_err"], 1e-15)
        self.assertLess(summary["max_uy_a_rel_err"], 1e-15)
        self.assertLess(summary["max_uy_b_rel_err"], 1e-15)
        self.assertAlmostEqual(
            summary["energy_a_J"], DISCRETE_T3_REF_ENERGY_STEEL_J, places=12)
        self.assertAlmostEqual(
            summary["energy_b_J"], DISCRETE_T3_REF_ENERGY_ALUMINUM_J, places=12)
        self.assertAlmostEqual(
            summary["peak_vm_ref_Pa"], DISCRETE_T3_REF_PEAK_VM_PA, places=5)
        self.assertLess(summary["max_stress_a_abs_err_Pa"], 1e-9)
        self.assertLess(summary["max_stress_b_abs_err_Pa"], 1e-9)
        self.assertLess(summary["max_react_a_abs_err_N"], 1e-9)
        self.assertLess(summary["max_react_b_abs_err_N"], 1e-9)
        self.assertAlmostEqual(
            summary["moment_a_Nm"], DISCRETE_T3_REF_CLAMP_MOMENT_NM, places=9)
        self.assertAlmostEqual(
            summary["moment_b_Nm"], DISCRETE_T3_REF_CLAMP_MOMENT_NM, places=9)

        # 2. Témoin d'une erreur commune d'échelle (+0,1 % sur A ET B) :
        # le ratio u_B / u_A reste exactement 3.0, mais le contrôle absolu
        # contre la référence discrète T3 la rejette immédiatement.
        common_scale = 1.001
        scaled_a = format_from_ref(ref["A"], disp_scale=common_scale)
        scaled_b = format_from_ref(ref["B"], disp_scale=common_scale)
        for ref_a, ref_b in zip(
                DISCRETE_T3_REF_TIP_UY_STEEL_M,
                DISCRETE_T3_REF_TIP_UY_ALUMINUM_M):
            self.assertAlmostEqual(
                (ref_b * common_scale) / (ref_a * common_scale),
                3.0, places=15)
        with self.assertRaisesRegex(EditorError, "référence discrète T3"):
            verify_cantilever_ab_results(scaled_a, scaled_b, reference=ref)

        # 3. Témoin signe de cisaillement inversé sur A ET B à von Mises inchangé.
        flip_shear = lambda rows: [(sx, sy, -tau, vm) for sx, sy, tau, vm in rows]
        bad_shear_a = format_from_ref(ref["A"], stress_transform=flip_shear)
        bad_shear_b = format_from_ref(ref["B"], stress_transform=flip_shear)
        with self.assertRaisesRegex(EditorError, "contraintes des 32 cellules"):
            verify_cantilever_ab_results(bad_shear_a, bad_shear_b, reference=ref)

        # 4. Témoin permutation des 32 cellules.
        permute_cells = lambda rows: rows[1:] + rows[:1]
        bad_perm_a = format_from_ref(ref["A"], stress_transform=permute_cells)
        with self.assertRaisesRegex(EditorError, "contraintes des 32 cellules"):
            verify_cantilever_ab_results(bad_perm_a, good_b, reference=ref)

        # 5. Témoins valeurs non finies (NaN / Inf) dans déplacements, réactions, contraintes, SOLVE.
        nan_u_b = format_from_ref(
            ref["B"], disp_override={i: (math.nan, math.nan) for i in range(3, 27)})
        with self.assertRaisesRegex(EditorError, "non finie"):
            verify_cantilever_ab_results(good_a, nan_u_b, reference=ref)
        inf_a = format_from_ref(ref["A"], disp_override={10: (math.inf, 0.0)})
        inf_b = format_from_ref(ref["B"], disp_override={10: (math.inf, 0.0)})
        with self.assertRaisesRegex(EditorError, "non finie"):
            verify_cantilever_ab_results(inf_a, inf_b, reference=ref)
        nan_react = format_from_ref(ref["A"], react_override={0: (math.nan, 0.0)})
        with self.assertRaisesRegex(EditorError, "non finie"):
            verify_cantilever_ab_results(nan_react, good_b, reference=ref)
        nan_stress = format_from_ref(
            ref["A"],
            stress_transform=lambda rows: [(math.nan, *rows[0][1:])] + rows[1:])
        with self.assertRaisesRegex(EditorError, "non finie"):
            verify_cantilever_ab_results(nan_stress, good_b, reference=ref)
        nan_solve = format_from_ref(ref["A"], solve_line="SOLVE 52 nan")
        with self.assertRaisesRegex(EditorError, "SOLVE invalide"):
            verify_cantilever_ab_results(nan_solve, good_b, reference=ref)

        # 6. Effectifs incohérents et contenu superflu après END refusés.
        with self.assertRaisesRegex(EditorError, "effectif 27 attendu"):
            verify_cantilever_ab_results(
                format_from_ref(ref["A"], truncate_section="REACTIONS"),
                good_b, reference=ref)
        with self.assertRaisesRegex(EditorError, "effectif 32 attendu"):
            verify_cantilever_ab_results(
                format_from_ref(ref["A"], truncate_section="STRESSES"),
                good_b, reference=ref)
        with self.assertRaisesRegex(EditorError, "superflu après END"):
            verify_cantilever_ab_results(
                format_from_ref(ref["A"], extra_tail="EXTRA"),
                good_b, reference=ref)

        # 7. Violation du moment à l'encastrement refusée.
        bad_moment_a = format_from_ref(ref["A"], moment_offset=10.0)
        with self.assertRaisesRegex(EditorError, "moment à l'encastrement"):
            verify_cantilever_ab_results(bad_moment_a, good_b, reference=ref)

        # 8. Témoins de mutation ±1000 N verticaux à même abscisse (appuis et
        # DDL libres, cas A et B) : les 3 bilans globaux (Rx, Ry, Mz) restent
        # inchangés, mais le contrôle des 54 composantes de réactions rejette
        # chacune des 6 mutations.
        for case_label in ("A", "B"):
            ref_case = ref[case_label]
            for i_pos, i_neg in ((0, 1), (3, 4), (24, 25)):
                self.assertAlmostEqual(
                    ref_case["nodes"][i_pos][0],
                    ref_case["nodes"][i_neg][0],
                    places=15)
                mut_react = list(ref_case["react"])
                mut_react[i_pos] = (mut_react[i_pos][0], mut_react[i_pos][1] + 1000.0)
                mut_react[i_neg] = (mut_react[i_neg][0], mut_react[i_neg][1] - 1000.0)
                self.assertAlmostEqual(
                    math.fsum(r[0] for r in mut_react), 0.0, places=9)
                self.assertAlmostEqual(
                    math.fsum(r[1] for r in mut_react), 10000.0, places=9)
                self.assertAlmostEqual(
                    math.fsum(
                        x * ry - y * rx
                        for (x, y), (rx, ry) in zip(ref_case["nodes"], mut_react)),
                    DISCRETE_T3_REF_CLAMP_MOMENT_NM,
                    places=9)
                mut_text = format_from_ref(
                    ref_case,
                    react_override={
                        i_pos: mut_react[i_pos],
                        i_neg: mut_react[i_neg],
                    })
                args = (mut_text, good_b) if case_label == "A" else (good_a, mut_text)
                with self.assertRaisesRegex(
                        EditorError,
                        rf"réaction nodale \({case_label}\) nœud {i_pos + 1} hors"):
                    verify_cantilever_ab_results(*args, reference=ref)

        # 9. Contrôle SOLVE : résidu fini trop élevé et itérations incohérentes.
        with self.assertRaisesRegex(EditorError, r"résidu SOLVE \(A\) trop élevé"):
            verify_cantilever_ab_results(
                format_from_ref(ref["A"], solve_line="SOLVE 52 1e-3"),
                good_b, reference=ref)
        with self.assertRaisesRegex(EditorError, r"résidu SOLVE \(B\) trop élevé"):
            verify_cantilever_ab_results(
                good_a,
                format_from_ref(ref["B"], solve_line="SOLVE 52 1e-8"),
                reference=ref)
        with self.assertRaisesRegex(EditorError, r"itérations SOLVE \(A\) incohérentes"):
            verify_cantilever_ab_results(
                format_from_ref(ref["A"], solve_line="SOLVE 0 1.6e-11"),
                good_b, reference=ref)
        with self.assertRaisesRegex(EditorError, r"itérations SOLVE \(B\) incohérentes"):
            verify_cantilever_ab_results(
                good_a,
                format_from_ref(ref["B"], solve_line="SOLVE 0 1.6e-11"),
                reference=ref)
        with self.assertRaisesRegex(EditorError, "ligne SOLVE invalide"):
            verify_cantilever_ab_results(
                format_from_ref(ref["A"], solve_line="SOLVE -1 1.6e-11"),
                good_b, reference=ref)


class ExampleAndCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-editor-cli-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(EDITOR_RUN), *args],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)

    def test_example_script_reproducible_analytic(self):
        out = self.temp / "example"
        proc = subprocess.run(
            [sys.executable, str(EXAMPLE_SCRIPT), str(out)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        report = json.loads(proc.stdout)
        self.assertEqual(report["nodes"], 4)
        self.assertEqual(report["triangles"], 2)
        sigma = report["force_N"] / (report["H_m"] * report["thickness_m"])
        self.assertAlmostEqual(report["sigma_xx_Pa"], sigma, places=9)
        self.assertAlmostEqual(report["sigma_xx_Pa"], 21e6, places=6)
        self.assertAlmostEqual(
            report["u_x_L_m"], sigma * report["L_m"] / report["E_Pa"],
            places=15)
        self.assertAlmostEqual(report["u_x_L_m"], 1e-4, places=12)
        self.assertAlmostEqual(
            report["u_y_top_m"],
            -report["nu"] * sigma * report["H_m"] / report["E_Pa"],
            places=15)
        self.assertAlmostEqual(report["u_y_top_m"], -6e-6, places=12)
        model = EditorModel.load(out / "model.json")
        self.assertEqual(
            [(c.node, c.axis, c.value_m) for c in model.constraints],
            [(1, "x", 0.0), (1, "y", 0.0), (3, "x", 0.0)])
        self.assertEqual(
            [(f.node, f.axis, f.value_N) for f in model.forces],
            [(2, "x", 21000.0), (4, "x", 21000.0)])
        self.assertEqual(model.groups.nodes, {"bottom_left": (1,)})
        self.assertEqual(set(model.groups.edges),
                         {"left", "right", "bottom", "top"})
        self.assertEqual(model.groups.cells, {"body": (1, 2)})
        # Contrôle indépendant des charges nodales contre l'équilibre.
        right_nodes = model.nodes_in_group("right")
        left_nodes = set(model.nodes_in_group("left"))
        self.assertEqual(right_nodes, [2, 4])
        self.assertEqual(left_nodes, {1, 3})
        self.assertEqual(len(model.forces), 2)
        for node_id in right_nodes:
            forces = [item for item in model.forces
                      if item.node == node_id]
            self.assertEqual(
                [(item.axis, item.value_N) for item in forces],
                [("x", 21000.0)])
            expected = (0.1 * model.thickness_m) * 21e6
            self.assertAlmostEqual(forces[0].value_N, expected, places=9)
        total_x = math.fsum(
            item.value_N for item in model.forces if item.axis == "x")
        total_y = math.fsum(
            item.value_N for item in model.forces if item.axis == "y")
        xs = [node.x_m for node in model.nodes]
        ys = [node.y_m for node in model.nodes]
        height = max(ys) - min(ys)
        self.assertEqual(total_y, 0.0)
        self.assertAlmostEqual(total_x, 42000.0, places=9)
        sigma = total_x / (height * model.thickness_m)
        self.assertAlmostEqual(sigma, 21e6, places=6)
        moment = math.fsum(
            -model.nodes[item.node - 1].y_m * item.value_N
            for item in model.forces if item.axis == "x")
        self.assertAlmostEqual(moment, -42000.0 * height / 2.0, places=6)
        self.assertEqual(max(xs) - min(xs), 1.0)
        self.assertEqual(
            (out / "model.plane.txt").read_text(encoding="ascii"),
            model.to_plane_text())
        first = (out / "model.json").read_bytes()
        again = subprocess.run(
            [sys.executable, str(EXAMPLE_SCRIPT), str(out)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual((out / "model.json").read_bytes(), first)
        self.assertEqual(json.loads(again.stdout), report)

    def test_cli_import_export_validate(self):
        model_path = self.temp / "nested" / "model.json"
        plane_path = self.temp / "nested" / "model.plane.txt"
        proc = self.run_cli(
            "import", str(EXAMPLE_MSH), "--unit", "mm",
            "--E", "210e9", "--nu", "0.3", "--thickness", "0.01",
            "--model", str(model_path), "--plane", str(plane_path))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")
        expected = import_gmsh(
            EXAMPLE_MSH, unit="mm", E_Pa=210e9, nu=0.3, thickness_m=0.01)
        loaded = EditorModel.load(model_path)
        self.assertEqual(loaded.to_dict(), expected.to_dict())
        self.assertEqual(plane_path.read_text(encoding="ascii"),
                         expected.to_plane_text())

        validate = self.run_cli("validate", str(model_path))
        self.assertEqual((validate.returncode, validate.stdout,
                          validate.stderr), (0, "", ""))
        exported = self.temp / "export.txt"
        export = self.run_cli("export", str(model_path), str(exported))
        self.assertEqual((export.returncode, export.stdout, export.stderr),
                         (0, "", ""))
        self.assertEqual(exported.read_bytes(), plane_path.read_bytes())

        model_only = self.temp / "only.json"
        proc_m = self.run_cli(
            "import", str(EXAMPLE_MSH), "--unit", "m",
            "--E", "1", "--nu", "0", "--thickness", "1",
            "--model", str(model_only))
        self.assertEqual(proc_m.returncode, 0, proc_m.stderr)
        self.assertEqual(EditorModel.load(model_only).nodes[1].x_m, 1000.0)
        zero_model = self.temp / "zero.json"
        proc_zero = self.run_cli(
            "import", str(EXAMPLE_MSH), "--unit", "m",
            "--E", "1", "--nu", "0e-400", "--thickness", "1",
            "--model", str(zero_model))
        self.assertEqual(proc_zero.returncode, 0, proc_zero.stderr)
        self.assertEqual(EditorModel.load(zero_model).material.nu, 0.0)

    def test_cli_usage_and_error_codes(self):
        proc = self.run_cli()
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertIn("erreur :", proc.stderr)
        for args in (
            ("inconnue",),
            ("export", "a"),
            ("validate",),
            ("import", str(EXAMPLE_MSH)),
            ("import", str(EXAMPLE_MSH), "--unit", "mm",
             "--E", "1", "--nu", "0", "--thickness", "1"),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "1",
             "--nu", "0", "--thickness", "1", "--model", "a", "--x", "b"),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--unit", "m",
             "--E", "1", "--nu", "0", "--thickness", "1", "--model", "a"),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "1",
             "--nu", "0", "--thickness", "1", "--model"),
        ):
            with self.subTest(args=args):
                proc = self.run_cli(*args)
                self.assertEqual(proc.returncode, 2)
                self.assertEqual(proc.stdout, "")

        bad = self.temp / "bad.msh"
        bad.write_text("pas un msh\n", encoding="utf-8")
        model_target = self.temp / "target.json"
        model_target.write_text("ancien\n", encoding="utf-8")
        error_cases = [
            ("import", str(EXAMPLE_MSH), "--unit", "cm", "--E", "1",
             "--nu", "0", "--thickness", "1", "--model",
             str(model_target)),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "nan",
             "--nu", "0", "--thickness", "1", "--model",
             str(model_target)),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "1",
             "--nu", "0.5", "--thickness", "1", "--model",
             str(model_target)),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "1",
             "--nu", "0", "--thickness", "1e-320", "--model",
             str(model_target)),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "1",
             "--nu", "1e-400", "--thickness", "1", "--model",
             str(model_target)),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "1e-400",
             "--nu", "0", "--thickness", "1", "--model",
             str(model_target)),
            ("import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "1",
             "--nu", "０.３", "--thickness", "1", "--model",
             str(model_target)),
            ("import", str(self.temp / "absent.msh"), "--unit", "mm",
             "--E", "1", "--nu", "0", "--thickness", "1", "--model",
             str(model_target)),
            ("import", str(bad), "--unit", "mm", "--E", "1", "--nu", "0",
             "--thickness", "1", "--model", str(model_target)),
            ("export", str(bad), str(self.temp / "out.txt")),
            ("validate", str(bad)),
        ]
        for args in error_cases:
            with self.subTest(args=args[:2]):
                proc = self.run_cli(*args)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, "")
                self.assertIn("erreur :", proc.stderr)
        self.assertEqual(model_target.read_text(encoding="utf-8"),
                         "ancien\n")
        self.assertFalse((self.temp / "out.txt").exists())
        self.assertEqual(
            sorted(p.name for p in self.temp.iterdir()),
            ["bad.msh", "target.json"])


    def test_cli_refuses_path_collisions_aliases_and_links(self):
        source = self.temp / "source.msh"
        shutil.copyfile(EXAMPLE_MSH, source)
        original = source.read_bytes()
        model = self.temp / "model.json"
        plane = self.temp / "model.txt"

        for label, args in (
            ("model=msh", (
                "import", str(source), "--unit", "mm", "--E", "1",
                "--nu", "0", "--thickness", "1", "--model",
                str(source))),
            ("plane=msh", (
                "import", str(source), "--unit", "mm", "--E", "1",
                "--nu", "0", "--thickness", "1", "--model",
                str(model), "--plane", str(source))),
            ("model=plane", (
                "import", str(source), "--unit", "mm", "--E", "1",
                "--nu", "0", "--thickness", "1", "--model",
                str(model), "--plane", str(model))),
        ):
            with self.subTest(label=label):
                if model.exists():
                    model.unlink()
                proc = self.run_cli(*args)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, "")
                self.assertIn("collision", proc.stderr)
                self.assertEqual(source.read_bytes(), original)
                self.assertFalse(model.exists())

        relative_dir = self.temp / "sub"
        relative_dir.mkdir()
        alias_symlink = self.temp / "alias.msh"
        alias_symlink.symlink_to(source)
        alias_hard = self.temp / "hard.msh"
        os.link(source, alias_hard)
        for label, alias in (
            ("symlink", alias_symlink),
            ("hardlink", alias_hard),
            ("relative alias", relative_dir / ".." / "source.msh"),
        ):
            with self.subTest(alias=label):
                if model.exists():
                    model.unlink()
                proc = self.run_cli(
                    "import", str(source), "--unit", "mm",
                    "--E", "1", "--nu", "0", "--thickness", "1",
                    "--model", str(alias))
                self.assertEqual(proc.returncode, 1)
                self.assertIn("collision", proc.stderr)
                self.assertEqual(source.read_bytes(), original)
                self.assertFalse(model.exists())

        proc = self.run_cli(
            "import", str(EXAMPLE_MSH), "--unit", "mm",
            "--E", "1", "--nu", "0", "--thickness", "1",
            "--model", str(model), "--plane", str(plane))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        model_bytes = model.read_bytes()
        export_symlink = self.temp / "export_alias.txt"
        export_symlink.symlink_to(model)
        export_hard = self.temp / "export_hard.txt"
        os.link(model, export_hard)
        for label, target in (
            ("same", model),
            ("symlink", export_symlink),
            ("hardlink", export_hard),
            ("relative alias", relative_dir / ".." / "model.json"),
        ):
            with self.subTest(export=label):
                proc = self.run_cli(
                    "export", str(model), str(target))
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, "")
                self.assertIn("collision", proc.stderr)
                self.assertEqual(model.read_bytes(), model_bytes)

    def test_cli_reports_recovery_path_on_interrupt_restore_failure(self):
        model = self.temp / "model.json"
        plane = self.temp / "plane.txt"
        model.write_text("ancien modele\n", encoding="utf-8")
        plane.write_text("ancien plane\n", encoding="utf-8")
        real_replace = editor_model.os.replace

        def flaky(source, destination):
            if str(source).endswith(".tmp") and Path(destination) == plane:
                raise KeyboardInterrupt()
            if str(source).endswith(".bak"):
                raise OSError("restauration impossible")
            return real_replace(source, destination)

        stderr = io.StringIO()
        with mock.patch.object(
                editor_model.os, "replace", side_effect=flaky), \
                contextlib.redirect_stderr(stderr):
            code = editor_run.main([
                "import", str(EXAMPLE_MSH), "--unit", "mm", "--E", "1",
                "--nu", "0", "--thickness", "1",
                "--model", str(model), "--plane", str(plane),
            ])
        self.assertEqual(code, 130)
        text = stderr.getvalue()
        self.assertIn("opération interrompue", text)
        self.assertIn("récupération", text)
        self.assertIn(".bak", text)
        self.assertTrue(
            any(p.name.endswith(".bak") for p in self.temp.iterdir()))

    def test_cli_import_no_partial_output_when_plane_fails(self):
        model = self.temp / "new.json"
        plane_dir = self.temp / "plane_dir"
        plane_dir.mkdir()
        proc = self.run_cli(
            "import", str(EXAMPLE_MSH), "--unit", "mm",
            "--E", "1", "--nu", "0", "--thickness", "1",
            "--model", str(model), "--plane", str(plane_dir))
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        self.assertIn("erreur :", proc.stderr)
        self.assertFalse(model.exists())

        existing = self.temp / "existing.json"
        existing.write_text("ancien\n", encoding="utf-8")
        proc = self.run_cli(
            "import", str(EXAMPLE_MSH), "--unit", "mm",
            "--E", "1", "--nu", "0", "--thickness", "1",
            "--model", str(existing), "--plane", str(plane_dir))
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(
            existing.read_text(encoding="utf-8"), "ancien\n")

        blocker = self.temp / "blocker"
        blocker.write_text("fichier\n", encoding="utf-8")
        missing_model = self.temp / "missing.json"
        proc = self.run_cli(
            "import", str(EXAMPLE_MSH), "--unit", "mm",
            "--E", "1", "--nu", "0", "--thickness", "1",
            "--model", str(missing_model),
            "--plane", str(blocker / "plane.txt"))
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(missing_model.exists())
        self.assertEqual(
            sorted(p.name for p in self.temp.iterdir()),
            ["blocker", "existing.json", "plane_dir"])


class FoldedMeshTests(unittest.TestCase):
    def test_import_folded_edge_both_units(self):
        for unit in ("m", "mm"):
            for face in ("1 2 4", "2 1 4", "4 2 1"):
                with self.subTest(unit=unit, face=face):
                    text = make_msh(
                        BASE_NODES + ["4 0.1 0.2 0"],
                        BASE_ELEMENTS + ["2 2 0 " + face])
                    with self.assertRaisesRegex(GmshError, "même côté"):
                        parse_gmsh_text(text, unit=unit)

    def test_three_owners_take_priority_over_fold(self):
        for second, third in (("1 4 2", "5 1 2"), ("5 1 2", "1 4 2")):
            with self.subTest(second=second):
                text = make_msh(
                    BASE_NODES + ["4 0 -1 0", "5 2 1 0"],
                    BASE_ELEMENTS + ["2 2 0 " + second, "3 2 0 " + third])
                with self.assertRaisesRegex(
                        GmshError, "plus de deux triangles") as error:
                    parse_gmsh_text(text, unit="m")
                self.assertNotIn("même côté", str(error.exception))

    def test_winding_and_interior_group_preserved(self):
        for first in ("1 2 3", "2 1 3"):
            for second in ("1 2 4", "2 1 4", "4 2 1"):
                with self.subTest(first=first, second=second):
                    text = make_msh(
                        BASE_NODES + ["4 0 -1 0"],
                        ["1 2 0 " + first, "2 2 0 " + second, "3 1 2 7 1 1 2"],
                        physical_names=['1 7 "joint"'])
                    mesh = parse_gmsh_text(text, unit="m")
                    model = mesh.to_model(2e9, 0.2, 0.01)
                    restored = EditorModel.loads(model.to_json())
                    self.assertEqual(restored.groups.edges["joint"], ((1, 2),))
                    plane = restored.to_plane_text()
                    self.assertEqual(plane, model.to_plane_text())
                    for index, face in enumerate((first, second), 1):
                        self.assertEqual(restored.triangles[index - 1].nodes,
                                         tuple(map(int, face.split())))
                        self.assertIn(f"element {index} {face}", plane.splitlines())

    def test_folded_after_edit_and_on_reload(self):
        model = read_gmsh(EXAMPLE_MSH, unit="mm").to_model(2e9, 0.2, 0.01)
        data = model.to_dict()
        # Le nœud 3 passe sous la diagonale 1–4 sans aplatir le triangle.
        data["nodes"][2].update(x_m=0.5, y_m=0.05)
        with self.assertRaisesRegex(ModelError, "même côté"):
            EditorModel.loads(json.dumps(data))
        model.nodes[2] = Node(3, 0.5, 0.05)
        for action in (model.validate, model.validate_ready_for_solve,
                       model.to_json, model.to_plane_text):
            with self.subTest(action=action.__name__):
                with self.assertRaisesRegex(ModelError, "même côté"):
                    action()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "existing.json"
            original = b'{"existing": true}\r\n'
            target.write_bytes(original)
            with self.assertRaisesRegex(ModelError, "même côté"):
                model.save(target)
            self.assertEqual(target.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
