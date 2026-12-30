"""Pure-Python tests for optional write_vtu(cell_groups=...) export."""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import catory  # noqa: E402
from test_vtu_chain import validate_vtu  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


class Groups(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.vtu"

    def thermal(self, mesh, unit="degC"):
        n = len(mesh.points)
        return catory.ThermalResult(mesh, [20.0] * n, [0.0] * n,
                                    [(0.0,) * mesh.dim] * len(mesh.cells),
                                    unit, 0, 0.0, {}, "cg", 0)

    def mechanical(self, mesh):
        n, m = len(mesh.points), len(mesh.cells)
        zero = [(0.0,) * mesh.dim] * n
        width = 3 if mesh.dim == 2 else 6
        stress = [(float(i + 1),) + (0.0,) * (width - 1) for i in range(m)]
        vm = [float(i + 1) for i in range(m)]
        return catory.MechanicalResult(mesh, zero, zero, stress, vm, 0, 0.0, {}, "cg", 0)

    def masks(self):
        return {a.get("Name"): (a.get("type"), a.text.split())
                for a in ET.parse(self.path).findall(".//CellData/DataArray")
                if a.get("Name").startswith("group_")}

    def test_gmsh_v22_named_xml_and_field_alignment(self):
        msh = self.path.with_suffix(".msh")
        msh.write_text("""$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
2 7 "béton & acier"
2 9 "âme"
$EndPhysicalNames
$Nodes
4
11 0 0 0
22 1 0 0
33 1 1 0
44 0 1 0
$EndNodes
$Elements
2
91 2 2 9 1 11 33 22
17 2 2 7 2 11 33 44
$EndElements
""", encoding="utf-8")
        mesh, groups = catory.read_gmsh(msh)
        r = self.mechanical(mesh)
        r.write_vtu(self.path, cell_groups=groups)
        self.assertEqual(self.masks(), {"group_âme": ("UInt8", ["1", "0"]),
                                        "group_béton & acier": ("UInt8", ["0", "1"])})
        _, cell = validate_vtu(self.path, dim=2, expected_measure=1.0, expected_groups=groups)
        self.assertEqual(cell["von_mises_Pa"], (1.0, 2.0))
        self.assertEqual(cell["group_âme"], (1, 0))
        self.assertEqual(cell["group_béton & acier"], (0, 1))

    def test_gmsh_v22_and_v41_fixtures(self):
        for fixture, dim, expected_names in (
                ("series_2d_v41.msh", 2, {"stiff", "soft"}),
                ("tetra_v22.msh", 3, {"10"}),
                ("tetra_v41.msh", 3, {"body"})):
            with self.subTest(fixture=fixture):
                mesh, groups = catory.read_gmsh(DATA / fixture)
                self.assertEqual(set(groups), expected_names)
                for result in (self.mechanical(mesh), self.thermal(mesh, "K")):
                    result.write_vtu(self.path, cell_groups=groups)
                    _, cell = validate_vtu(self.path, dim=dim, expected_groups=groups)
                    for name, group in groups.items():
                        mask = cell["group_" + name]
                        self.assertEqual([i for i, v in enumerate(mask) if v == 1],
                                         list(group.cells))

    def test_overlap_determinism_and_legacy(self):
        m = catory.box(1, 1, 1, 1, 1, 1)
        r = self.thermal(m)
        r.write_vtu(self.path)
        before = self.path.read_bytes()
        r.write_vtu(self.path, cell_groups={})
        self.assertEqual(self.path.read_bytes(), before)
        groups = {"a": m.cell_group([0, 2]), "b": m.cell_group([2, 4])}
        r.write_vtu(self.path, cell_groups=groups)
        first = self.path.read_bytes()
        self.assertEqual(self.masks(), {"group_a": ("UInt8", list("101000")),
                                        "group_b": ("UInt8", list("001010"))})
        validate_vtu(self.path, dim=3, expected_measure=1.0, expected_groups=groups)
        r.write_vtu(self.path, cell_groups=dict(reversed(groups.items())))
        self.assertEqual(self.path.read_bytes(), first)

    def test_refusal_before_write(self):
        m = catory.box(1, 1, 1, 1, 1, 1)
        other = catory.box(1, 1, 1, 1, 1, 1)
        for r in (self.thermal(m), self.mechanical(m)):
            self.path.write_bytes(b"keep")
            for groups in ([], {"a": other.cell_group([1])}, {"b": [1]},
                           {"": m.cell_group([0])}, {" ": m.cell_group([0])},
                           {"a\0b": m.cell_group([1])}, {"a\nb": m.cell_group([1])},
                           {"a\x7fb": m.cell_group([1])}, {1: m.cell_group([1])}):
                with self.subTest(result=type(r).__name__, groups=groups):
                    with self.assertRaises(catory.OutputError):
                        r.write_vtu(self.path, cell_groups=groups)
                    self.assertEqual(self.path.read_bytes(), b"keep")

    def test_changed_domain_cannot_relabel_results(self):
        for d in (2, 3):
            for build in (self.thermal, self.mechanical):
                for change in ("cells", "points", "replacement"):
                    with self.subTest(d=d, factory=build.__name__, change=change):
                        m = (catory.rectangle(1, 1, 1, 1) if d == 2
                             else catory.box(1, 1, 1, 1, 1, 1))
                        result = build(m)
                        result.write_vtu(self.path)
                        previous = self.path.read_bytes()
                        if change == "cells":
                            m.cells.reverse()
                        elif change == "points":
                            m.points[:] = [tuple(x + 2.0 for x in p) for p in m.points]
                        else:
                            result.mesh = (catory.rectangle(2, 1, 1, 1) if d == 2
                                           else catory.box(2, 1, 1, 1, 1, 1))
                        with self.assertRaisesRegex(catory.OutputError, "mesh changed"):
                            result.write_vtu(self.path)
                        self.assertEqual(self.path.read_bytes(), previous)

    def test_replace_preserves_binding_across_revalidation_and_restoration(self):
        for mesh in (catory.rectangle(1, 1, 1, 1), catory.box(1, 1, 1, 1, 1, 1)):
            for build in (self.thermal, self.mechanical):
                with self.subTest(dim=mesh.dim, factory=build.__name__):
                    result = build(mesh)
                    original = {"first": mesh.cell_group([0])}
                    result.write_vtu(self.path, cell_groups=original)
                    before = self.path.read_bytes()
                    mesh.cells.reverse()
                    catory.ThermalModel(mesh, 1., .1 if mesh.dim == 2 else None)
                    current = {"first": mesh.cell_group([0])}
                    copied = replace(result, iterations=1)
                    for stale in (result, copied):
                        with patch("builtins.open") as opened:
                            with self.assertRaisesRegex(catory.OutputError, "mesh changed"):
                                stale.write_vtu(self.path, cell_groups=current)
                            opened.assert_not_called()
                        self.assertEqual(self.path.read_bytes(), before)
                    # Explicit replacement by a distinct mesh is a new binding.
                    other = catory.Mesh(mesh.points, mesh.cells)
                    replace(result, mesh=other).write_vtu(self.path)
                    mesh.cells.reverse()
                    copied.write_vtu(self.path, cell_groups=original)
                    self.assertEqual(self.path.read_bytes(), before)

    def test_manual_invalid_mesh_is_rejected_at_use(self):
        broken = catory.rectangle(1, 1, 1, 1)
        broken.cells[0] = (0, 0, 0)
        for mesh in (None, object(), broken):
            for result in (catory.MechanicalResult(mesh, [], [], [], [], 0, 0., {}, "cg", 0),
                           catory.ThermalResult(mesh, [], [], [], "K", 0, 0., {}, "cg", 0)):
                with self.subTest(mesh=mesh, result=type(result).__name__):
                    with self.assertRaisesRegex(catory.ModelError, "mesh changed"):
                        result._require_geometry(catory.ModelError)
                    with self.assertRaisesRegex(catory.OutputError, "mesh changed"):
                        result.write_vtu(self.path)
                    self.assertFalse(self.path.exists())

    def test_stale_thermal_field_fails_atomically(self):
        for d in (2, 3):
            with self.subTest(d=d):
                m = (catory.rectangle(1, 1, 1, 1) if d == 2
                     else catory.box(1, 1, 1, 1, 1, 1))
                old = self.thermal(m)
                old.temperature[0] += 12.0
                m.points[:] = [tuple(2.0 * x for x in p) for p in m.points]
                model = (catory.PlaneModel(m, 1e9, .25, .1) if d == 2
                         else catory.SolidModel(m, 1e9, .25))
                fresh = self.thermal(catory.Mesh(m.points, m.cells))
                model.thermal_expansion(fresh, alpha=1e-5, reference=20, unit="degC")
                before = model.to_text()
                for stale in (old, replace(old, iterations=1)):
                    with self.assertRaisesRegex(catory.ModelError, "mesh changed"):
                        model.thermal_expansion(stale, alpha=1e-5, reference=20, unit="degC")
                    self.assertEqual(model.to_text(), before)

    def test_target_geometry_cannot_change_during_transfer(self):
        for d in (2, 3):
            with self.subTest(d=d):
                m = (catory.rectangle(1, 1, 1, 1) if d == 2
                     else catory.box(1, 1, 1, 1, 1, 1))
                model = (catory.PlaneModel(m, 1e9, .25, .1) if d == 2
                         else catory.SolidModel(m, 1e9, .25))
                before = model.to_text()
                m.cells.reverse()
                result = self.thermal(m)
                with self.assertRaisesRegex(catory.ModelError, "target mesh changed"):
                    model.thermal_expansion(result, alpha=1e-5, reference=20, unit="degC")
                m.cells.reverse()
                self.assertEqual(model.to_text(), before)

    def test_group_before_cell_reordering(self):
        for d in (2, 3):
            m = (catory.rectangle(1, 1, 2, 1) if d == 2
                 else catory.box(1, 1, 1, 1, 1, 1))
            old = m.cell_group([0, 1])
            m.cells[1], m.cells[2] = m.cells[2], m.cells[1]
            fresh = m.cell_group([0, 1])
            for build in (self.thermal, self.mechanical):
                with self.subTest(d=d, build=build.__name__):
                    r = build(m)
                    r.write_vtu(self.path, cell_groups={"region": fresh})
                    original = self.path.read_bytes()
                    with self.assertRaisesRegex(catory.OutputError, "connectivity"):
                        r.write_vtu(self.path, cell_groups={"region": old})
                    self.assertEqual(self.path.read_bytes(), original)
            with self.subTest(d=d, operation="equality"):
                self.assertNotEqual(old, fresh)
            thermal = catory.ThermalModel(m, 1, .1 if d == 2 else None)
            mat = catory.Material(young=50, poisson=.1, conductivity=2)
            law = (100., 1.)
            plastic = (catory.PlaneModel(m, 100, .1, .1, plastic=law) if d == 2
                       else catory.SolidModel(m, 100, .1, plastic=law))
            cases = [(thermal, lambda g: thermal.assign_material(g, mat)),
                     (thermal, lambda g: thermal.heat_capacity(2, group=g)),
                     (plastic, lambda g: plastic.assign_plastic(g, (200., 2.)))]
            if d == 2:
                plane = catory.PlaneModel(m, 100, .1, .1)
                cases.append((plane, lambda g: plane.assign_material(g, mat)))
            else:
                solid = catory.SolidModel(m, 100, .1)
                field = self.thermal(m)
                solid.thermal_expansion(field, alpha=1e-5, reference=20, unit="degC")
                cases.extend([(solid, lambda g: solid.assign_expansion(g, 2e-5)),
                              (solid, lambda g: solid.thermal_expansion(
                                  field, alpha=1e-5, reference=20, unit="degC",
                                  element_alpha={g: 3e-5}))])
            for number, (model, apply) in enumerate(cases):
                with self.subTest(d=d, operation=number):
                    original = model.to_text()
                    with self.assertRaisesRegex(catory.ModelError, "connectivity"):
                        apply(old)
                    self.assertEqual(model.to_text(), original)
                    apply(fresh)
                    self.assertNotEqual(model.to_text(), original)

    def test_group_from_temporary_renumbering(self):
        m = catory.rectangle(1, 1, 1, 1)
        model = catory.ThermalModel(m, 1, .1)
        original = model.to_text()
        m.cells.reverse()
        temporary = m.cell_group([0])
        with self.assertRaisesRegex(catory.ModelError, "connectivity"):
            model.heat_capacity(2, group=temporary)
        m.cells.reverse()
        self.assertEqual(model.to_text(), original)

    def test_group_survives_winding_and_unrelated_reorder(self):
        m = catory.rectangle(1, 1, 2, 1)
        group = m.cell_group([0])
        digest = hash(group)
        m.cells[0] = tuple(reversed(m.cells[0]))
        m.cells[1], m.cells[2] = m.cells[2], m.cells[1]
        other = m.cell_group([0])
        self.assertEqual(group, other)
        self.assertEqual(digest, hash(other))
        self.thermal(m).write_vtu(self.path, cell_groups={"region": group})
        self.assertEqual(self.masks()["group_region"][1], list("1000"))

    def test_mutated_mesh_group_out_of_range_refused(self):
        m = catory.rectangle(1, 1, 1, 1)
        g = m.cell_group([1])
        m.cells.pop()
        m.boundaries.clear()
        r = catory.ThermalResult(m, [20.0] * 4, [0.0] * 4, [(0.0, 0.0)],
                                 "degC", 0, 0.0, {}, "cg", 0)
        self.path.write_bytes(b"keep")
        with self.assertRaisesRegex(catory.OutputError, "connectivity"):
            r.write_vtu(self.path, cell_groups={"top": g})
        self.assertEqual(self.path.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
