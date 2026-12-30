"""Pure-Python tests for optional write_vtu(cell_groups=...) export."""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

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

    def test_mutated_mesh_group_out_of_range_refused(self):
        m = catory.rectangle(1, 1, 1, 1)
        g = m.cell_group([1])
        m.cells.pop()
        r = catory.ThermalResult(m, [20.0] * 4, [0.0] * 4, [(0.0, 0.0)],
                                 "degC", 0, 0.0, {}, "cg", 0)
        self.path.write_bytes(b"keep")
        with self.assertRaises(catory.OutputError):
            r.write_vtu(self.path, cell_groups={"top": g})
        self.assertEqual(self.path.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
