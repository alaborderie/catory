"""Gmsh mesh reader: formats, groups, negative cases and end-to-end solves."""

import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
REL = 1e-7


def close(test, got, expected, scale):
    test.assertEqual(len(got), len(expected))
    for g, e in zip(got, expected):
        test.assertLessEqual(abs(g - e), REL * scale, f"{got} != {expected}")


def canonical_boundaries(mesh):
    return {name: sorted(tuple(sorted(facet)) for facet in facets)
            for name, facets in mesh.boundaries.items()}


def read_vtu(path):
    piece = ET.parse(path).getroot().find("UnstructuredGrid/Piece")
    arrays = {a.get("Name"): (int(a.get("NumberOfComponents", 1)),
                              [float(v) for v in a.text.split()])
              for a in piece.iter("DataArray")}
    return piece, arrays


class Case(unittest.TestCase):
    def close(self, got, expected, scale):
        close(self, got, expected, scale)

    def mutated(self, fixture, replacements):
        text = (DATA / fixture).read_text()
        for old, new in replacements:
            self.assertIn(old, text, f"fixture {fixture} lacks {old!r}")
            text = text.replace(old, new, 1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "case.msh"
        path.write_text(text)
        return path


class Reader2D(Case):
    def test_v41_multiblock_nodes_and_groups(self):
        mesh, groups = catory.read_gmsh(DATA / "multiblock_v41.msh")
        self.assertEqual((mesh.dim, len(mesh.points), len(mesh.cells)), (2, 6, 5))
        self.assertEqual(mesh.points,
                         [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0),
                          (0.5, 0.5), (0.5, 0.0)])
        self.assertEqual(mesh.boundaries, {"load": [(2, 3)]})
        self.assertEqual(set(groups), {"plate"})
        self.assertEqual(groups["plate"].cells, (0, 1, 2, 3, 4))

    def test_v22_rectangle_matches_generator(self):
        generated = catory.rectangle(1.0, 1.0, 2, 1)
        mesh, groups = catory.read_gmsh(DATA / "rectangle_2x1_v22.msh")
        self.assertIsInstance(mesh, catory.Mesh)
        self.assertEqual(mesh.dim, 2)
        self.assertEqual(mesh.points, generated.points)
        self.assertEqual(mesh.cells, generated.cells)
        self.assertEqual(groups, {})
        self.assertEqual(canonical_boundaries(mesh),
                         canonical_boundaries(generated))
        for facets in mesh.boundaries.values():
            self.assertEqual(facets, sorted(facets))
            self.assertTrue(all(facet == tuple(sorted(facet)) for facet in facets))

    def test_v41_series_groups(self):
        mesh, groups = catory.read_gmsh(DATA / "series_2d_v41.msh")
        self.assertEqual((mesh.dim, len(mesh.points), len(mesh.cells)), (2, 10, 8))
        self.assertEqual(set(mesh.boundaries), {"left", "right", "bottom", "top"})
        self.assertEqual(set(groups), {"stiff", "soft"})
        for group in groups.values():
            self.assertIsInstance(group, catory.CellGroup)
            self.assertIs(group.mesh, mesh)
        self.assertEqual(groups["stiff"].cells, (0, 1, 2, 3))
        self.assertEqual(groups["soft"].cells, (4, 5, 6, 7))
        self.assertEqual(mesh.boundaries["left"], [(0, 5)])
        self.assertEqual(mesh.boundaries["right"], [(4, 9)])
        for name, facets in mesh.boundaries.items():
            self.assertEqual(facets, sorted(facets), name)
            self.assertTrue(all(facet == tuple(sorted(facet)) for facet in facets))

    def test_quoted_names_and_numeric_fallback(self):
        mesh, groups = catory.read_gmsh(DATA / "tetra_v22.msh")
        self.assertEqual(mesh.dim, 3)
        self.assertEqual(set(mesh.boundaries), {"1", "2", "3", "4", "5"})
        self.assertEqual(set(groups), {"10"})
        self.assertEqual(groups["10"].cells, tuple(range(6)))
        self.assertEqual({tuple(sorted(f)) for f in mesh.boundaries["1"]},
                         {(0, 2, 6), (0, 4, 6)})

        path = self.mutated("series_2d_v41.msh", [
            ('2 10 "stiff"', '2 10 "stiff layer"'),
            ('1 1 "left"', '1 1 "left edge"'),
        ])
        named_mesh, named_groups = catory.read_gmsh(path)
        self.assertIn("stiff layer", named_groups)
        self.assertEqual(named_groups["stiff layer"].cells, (0, 1, 2, 3))
        self.assertEqual(named_mesh.boundaries["left edge"], [(0, 5)])


class Reader3D(Case):
    def test_v41_box_matches_generator(self):
        generated = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        for fixture, names in (
                ("tetra_v22.msh", {(0, 2, 6), (0, 4, 6)}),
                ("tetra_v41.msh", {(0, 2, 6), (0, 4, 6)})):
            with self.subTest(fixture=fixture):
                mesh, groups = catory.read_gmsh(DATA / fixture)
                self.assertEqual(mesh.points, generated.points)
                self.assertEqual(mesh.cells, generated.cells)
                self.assertIsInstance(groups, dict)
                self.assertEqual(len(groups), 1)
                group = next(iter(groups.values()))
                self.assertIsInstance(group, catory.CellGroup)
                self.assertIs(group.mesh, mesh)
                self.assertEqual(group.cells, tuple(range(6)))
                boundary = "1" if fixture == "tetra_v22.msh" else "xmin"
                self.assertEqual({tuple(sorted(f)) for f in mesh.boundaries[boundary]},
                                 names)
                for facets in mesh.boundaries.values():
                    self.assertEqual(facets, sorted(facets))
                    self.assertTrue(all(facet == tuple(sorted(facet)) for facet in facets))

    def test_named_3d_groups(self):
        mesh, groups = catory.read_gmsh(DATA / "tetra_v41.msh")
        self.assertEqual(set(mesh.boundaries),
                         {"xmin", "xmax", "ymin", "zmin", "zmax"})
        self.assertEqual(set(groups), {"body"})


class EndToEnd2D(Case):
    E_STIFF, E_SOFT = 200e9, 100e9
    HEIGHT, THICKNESS, TRACTION = 1.0, 1.0, 100e6

    def test_two_materials_pcg_direct_and_vtu(self):
        mesh, groups = catory.read_gmsh(DATA / "series_2d_v41.msh")
        stiff = catory.Material(young=self.E_STIFF, poisson=0.0)
        soft = catory.Material(young=self.E_SOFT, poisson=0.0)
        model = catory.PlaneModel(mesh, self.E_STIFF, 0.0, self.THICKNESS)
        model.assign_material(groups["stiff"], stiff)
        model.assign_material(groups["soft"], soft)
        model.fix("left", ux=0.0)
        model.fix(0, uy=0.0)
        model.traction("right", tx=self.TRACTION)
        text = model.to_text()
        self.assertIn(f"material_element 1 {self.E_STIFF!r} 0.0", text)
        self.assertIn(f"material_element 5 {self.E_SOFT!r} 0.0", text)

        strain_stiff = self.TRACTION / self.E_STIFF
        strain_soft = self.TRACTION / self.E_SOFT
        max_u = strain_stiff * 1.0 + strain_soft * 1.0
        load = self.TRACTION * self.HEIGHT * self.THICKNESS
        interface_nodes = [n for n, (x, _) in enumerate(mesh.points)
                           if abs(x - 1.0) <= 1e-12]
        self.assertEqual(len(interface_nodes), 2)

        results = []
        for direct in (False, True):
            with self.subTest(direct=direct):
                result = model.solve(direct=direct)
                self.assertEqual(result.method, "ldlt" if direct else "cg")
                if direct:
                    self.assertGreater(result.factor_bytes, 0)
                else:
                    self.assertEqual(result.factor_bytes, 0)
                self.assertLessEqual(result.residual, 1e-8)
                for (x, y), displacement in zip(mesh.points, result.displacement):
                    if x <= 1.0:
                        ux = strain_stiff * x
                    else:
                        ux = strain_stiff * 1.0 + strain_soft * (x - 1.0)
                    self.close(displacement, (ux, 0.0), max_u)
                for cell, stress in enumerate(result.stress):
                    self.close(stress, (self.TRACTION, 0.0, 0.0), self.TRACTION)
                    self.close((result.von_mises[cell],), (self.TRACTION,),
                               self.TRACTION)
                # Traction continuity across the interface: identical sigma_xx
                # on both sides is the force balance at x = 1.
                for group in ("stiff", "soft"):
                    mean = math.fsum(result.stress[c][0] for c in groups[group]) / len(groups[group])
                    self.assertLessEqual(abs(mean - self.TRACTION), REL * self.TRACTION)
                left_reaction = sum(result.reaction[n][0] for n in mesh.nodes("left"))
                self.close((left_reaction,), (-load,), load)
                for node in interface_nodes:
                    self.close(result.reaction[node], (0.0, 0.0), load)
                self.assertLessEqual(abs(result.equilibrium["sum_fx_N"]), REL * load)
                results.append(result)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "series.vtu"
            results[1].write_vtu(path)
            piece, arrays = read_vtu(path)
        self.assertEqual(int(piece.get("NumberOfPoints")), len(mesh.points))
        self.assertEqual(int(piece.get("NumberOfCells")), len(mesh.cells))
        self.assertEqual(arrays["connectivity"][1],
                         [n for cell in mesh.cells for n in cell])
        self.assertEqual(arrays["offsets"][1],
                         [3 * (i + 1) for i in range(len(mesh.cells))])
        self.assertEqual(arrays["types"][1], [5] * len(mesh.cells))
        self.assertEqual(arrays["points"][1],
                         [v for p in mesh.points for v in p + (0.0,)])
        self.assertEqual(arrays["displacement_m"],
                         (3, [v for u in results[1].displacement for v in u + (0.0,)]))
        self.assertEqual(arrays["von_mises_Pa"], (1, results[1].von_mises))
        width, stress = arrays["stress_Pa"]
        self.assertEqual(width, 6)
        self.assertEqual(stress[0::6], [s[0] for s in results[1].stress])
        self.assertEqual(stress[1::6], [s[1] for s in results[1].stress])
        self.assertEqual(stress[3::6], [s[2] for s in results[1].stress])


class EndToEnd3D(Case):
    E, NU, TRACTION = 210e9, 0.3, 100e6

    def test_tetra_bar_uniaxial_tension(self):
        cases = (
            ("tetra_v22.msh", {"xmin": "1", "xmax": "2", "ymin": "3", "zmin": "4"}),
            ("tetra_v41.msh", {"xmin": "xmin", "xmax": "xmax",
                               "ymin": "ymin", "zmin": "zmin"}),
        )
        scale = self.TRACTION / self.E
        for fixture, names in cases:
            with self.subTest(fixture=fixture):
                mesh, _ = catory.read_gmsh(DATA / fixture)
                model = catory.SolidModel(mesh, self.E, self.NU)
                model.fix(names["xmin"], ux=0.0)
                model.fix(names["ymin"], uy=0.0)
                model.fix(names["zmin"], uz=0.0)
                model.traction(names["xmax"], tx=self.TRACTION)
                result = model.solve()
                self.assertEqual(result.method, "cg")
                for (x, y, z), displacement in zip(mesh.points, result.displacement):
                    self.close(displacement,
                               (scale * x, -self.NU * scale * y, -self.NU * scale * z),
                               scale)
                for stress, vm in zip(result.stress, result.von_mises):
                    self.close(stress, (self.TRACTION, 0.0, 0.0, 0.0, 0.0, 0.0),
                               self.TRACTION)
                    self.close((vm,), (self.TRACTION,), self.TRACTION)
                force = self.TRACTION * 1.0 * 1.0
                reaction = sum(result.reaction[n][0] for n in mesh.nodes(names["xmin"]))
                self.close((reaction,), (-force,), force)
                self.assertLessEqual(abs(result.equilibrium["sum_fx_N"]), REL * force)


class SharedFacetTests(Case):
    def test_reversed_and_folded_neighbors(self):
        # Reverse only the first cell, then move node 2 across a shared
        # facet. The folded meshes have positive signed measures throughout.
        cases = (
            ("rectangle_2x1_v22.msh", "7 2 2 0 1 1 2 5", "7 2 2 0 1 1 5 2",
             (0, 4, 1), "2 0.5 0.0 0.0", "2 -0.25 0.0 0.0"),
            ("series_2d_v41.msh", "11 1 2 7", "11 1 7 2",
             (0, 6, 1), "0.5 0.0 0.0", "-0.25 0.0 0.0"),
            ("tetra_v22.msh", "11 4 2 10 0 1 2 4 8", "11 4 2 10 0 1 4 2 8",
             (0, 3, 1, 7), "2 1.0 0.0 0.0", "2 0.5 0.75 0.25"),
            ("tetra_v41.msh", "11 1 2 4 8", "11 1 4 2 8",
             (0, 3, 1, 7), "1.0 0.0 0.0", "0.5 0.75 0.25"),
        )
        for fixture, original, reversed_cell, expected, node, moved in cases:
            reverse = ("\n" + original + "\n", "\n" + reversed_cell + "\n")
            move = ("\n" + node + "\n", "\n" + moved + "\n")
            with self.subTest(fixture=fixture, folded=False):
                mesh, _ = catory.read_gmsh(self.mutated(fixture, [reverse]))
                self.assertIsInstance(mesh, catory.Mesh)
                self.assertEqual(mesh.cells[0], expected)
                self.assertLess(mesh.signed_measure(0), 0)
            with self.subTest(fixture=fixture, folded=True):
                path = self.mutated(fixture, [reverse, move])
                with self.assertRaisesRegex(catory.ModelError, "same side of shared facet"):
                    catory.read_gmsh(path)


class Negative(Case):
    def assertBad(self, path, pattern):
        with self.assertRaisesRegex(catory.ModelError, pattern):
            catory.read_gmsh(path)

    def test_binary_files_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "binary.msh"
            path.write_bytes(b"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n\x00\x01")
            self.assertBad(path, "(?i)binary")
            path.write_text("$MeshFormat\n4.1 1 8\n$EndMeshFormat\n")
            self.assertBad(path, "(?i)binary")

    def test_unknown_version_names_the_version(self):
        path = self.mutated("rectangle_2x1_v22.msh",
                            [("2.2 0 8", "4.0 0 8")])
        self.assertBad(path, "4\\.0")

    def test_missing_required_sections(self):
        import re
        for section in ("Nodes", "Elements"):
            with self.subTest(section=section):
                text = (DATA / "rectangle_2x1_v22.msh").read_text()
                text = re.sub(rf"\${section}\n.*?\$End{section}\n", "", text,
                              flags=re.S)
                folder = tempfile.TemporaryDirectory()
                self.addCleanup(folder.cleanup)
                path = Path(folder.name) / "missing.msh"
                path.write_text(text)
                self.assertBad(path, f"\\${section}")

    def test_nonfinite_coordinate(self):
        for fixture, old, new in (
                ("rectangle_2x1_v22.msh", "2 0.5 0.0 0.0", "2 nan 0.0 0.0"),
                ("series_2d_v41.msh", "0.5 0.0 0.0", "nan 0.0 0.0")):
            with self.subTest(fixture=fixture):
                path = self.mutated(fixture, [(old, new)])
                self.assertBad(path, "non-finite")

    def test_duplicate_node_id(self):
        path = self.mutated("series_2d_v41.msh",
                            [("\n2\n3\n4\n", "\n2\n2\n4\n")])
        self.assertBad(path, "duplicate node id")

    def test_unknown_node_reference(self):
        path = self.mutated("rectangle_2x1_v22.msh",
                            [("7 2 2 0 1 1 2 5", "7 2 2 0 1 1 2 99")])
        self.assertBad(path, "unknown node id 99")

    def test_unsupported_element_type(self):
        path = self.mutated("rectangle_2x1_v22.msh",
                            [("7 2 2 0 1 1 2 5", "7 15 2 0 1 1 2 5")])
        self.assertBad(path, "unsupported Gmsh element type 15")
        path41 = self.mutated("series_2d_v41.msh",
                              [("2 1 2 4", "2 1 9 4")])
        self.assertBad(path41, "unsupported Gmsh element type 9")

    def test_boundary_facet_mismatch(self):
        path2 = self.mutated("rectangle_2x1_v22.msh",
                             [("1 1 2 1 1 1 4", "1 1 2 1 1 1 3")])
        self.assertBad(path2, "does not match any cell edge")
        path3 = self.mutated("tetra_v22.msh",
                             [("1 2 2 1 0 1 7 3", "1 2 2 1 0 1 2 3")])
        self.assertBad(path3, "does not match any cell face")

    def test_boundary_and_cell_name_collision(self):
        path = self.mutated("series_2d_v41.msh",
                            [('2 10 "stiff"', '2 10 "left"')])
        self.assertBad(path, "both a boundary group and a cell group")

    def test_empty_surface_group_dropped_cleanly(self):
        path = self.mutated("series_2d_v41.msh", [
            ("$PhysicalNames\n6", "$PhysicalNames\n7"),
            ('2 20 "soft"\n$EndPhysicalNames',
             '2 20 "soft"\n2 30 "empty"\n$EndPhysicalNames'),
            ("$Entities\n0 4 2 0", "$Entities\n0 4 3 0"),
            ("2 1 0 0 2 1 0 1 20 0\n$EndEntities",
             "2 1 0 0 2 1 0 1 20 0\n3 0 0 0 1 1 0 1 30 0\n$EndEntities"),
        ])
        mesh, groups = catory.read_gmsh(path)
        self.assertEqual(set(groups), {"stiff", "soft"})
        self.assertNotIn("empty", groups)
        self.assertEqual(len(mesh.cells), 8)

        path22 = self.mutated("rectangle_2x1_v22.msh", [
            ("$PhysicalNames\n4", "$PhysicalNames\n5"),
            ('1 4 "ymax"\n$EndPhysicalNames',
             '1 4 "ymax"\n2 30 "empty"\n$EndPhysicalNames'),
        ])
        mesh22, groups22 = catory.read_gmsh(path22)
        self.assertEqual(groups22, {})
        self.assertEqual(len(mesh22.cells), 4)

    def test_missing_entities_rejected_for_41(self):
        for fixture in ("series_2d_v41.msh", "tetra_v41.msh"):
            with self.subTest(fixture=fixture):
                import re
                text = (DATA / fixture).read_text()
                text = re.sub(r"\$Entities\n.*?\$EndEntities\n", "", text,
                              flags=re.S)
                folder = tempfile.TemporaryDirectory()
                self.addCleanup(folder.cleanup)
                path = Path(folder.name) / "noentities.msh"
                path.write_text(text)
                self.assertBad(path, "requires an \\$Entities section")

    def test_undeclared_node_block_entity(self):
        cases = (
            ("series_2d_v41.msh", "2 1 0 10", 2, 99),
            ("tetra_v41.msh", "3 1 0 8", 3, 99),
            ("multiblock_v41.msh", "1 7 0 2", 1, 99),
            ("multiblock_v41.msh", "1 7 0 2", 2, 7),
            ("series_2d_v41.msh", "2 1 0 10", 0, 1),
        )
        for fixture, header, dim, tag in cases:
            with self.subTest(fixture=fixture, dim=dim, tag=tag):
                replacement = f"{dim} {tag} 0 {header.split()[-1]}"
                path = self.mutated(fixture, [(f"\n{header}\n", f"\n{replacement}\n")])
                self.assertBad(path, r"^invalid Gmsh file: node block references undeclared entity "
                                     rf"\(dimension {dim}, tag {tag}\)$")
        bad_dim = self.mutated("series_2d_v41.msh", [("\n2 1 0 10\n", "\n4 1 0 10\n")])
        self.assertBad(bad_dim, r"invalid node entity dimension 4")

    def test_unknown_entity_reference_rejected(self):
        path = self.mutated("series_2d_v41.msh",
                            [("2 1 2 4", "2 99 2 4")])
        self.assertBad(path, "undeclared entity .*tag 99")

    def test_nonplanar_2d_rejected(self):
        for fixture, old, new in (
                ("rectangle_2x1_v22.msh", "2 0.5 0.0 0.0", "2 0.5 0.0 2.0"),
                ("series_2d_v41.msh", "0.5 0.0 0.0", "0.5 0.0 2.0")):
            with self.subTest(fixture=fixture):
                path = self.mutated(fixture, [(old, new)])
                self.assertBad(path, "nonplanar")

    def test_duplicate_element_id_rejected(self):
        path22 = self.mutated("rectangle_2x1_v22.msh",
                              [("10 2 2 0 4 2 6 5", "9 2 2 0 4 2 6 5")])
        self.assertBad(path22, "duplicate element id 9")
        path41 = self.mutated("series_2d_v41.msh",
                              [("18 4 10 9", "17 4 10 9")])
        self.assertBad(path41, "duplicate element id 17")

    def test_nonpositive_element_id_rejected(self):
        path22 = self.mutated("rectangle_2x1_v22.msh",
                              [("7 2 2 0 1 1 2 5", "0 2 2 0 1 1 2 5")])
        self.assertBad(path22, "element id must be positive")
        path41 = self.mutated("series_2d_v41.msh",
                              [("11 1 2 7", "-3 1 2 7")])
        self.assertBad(path41, "element id must be positive")

    def test_tag_bounds_validated_for_41(self):
        path = self.mutated("series_2d_v41.msh",
                            [("1 10 1 10", "1 10 1 x")])
        self.assertBad(path, "expected an integer .*node tag")
        path = self.mutated("series_2d_v41.msh",
                            [("1 10 1 10", "1 10 1 11")])
        self.assertBad(path, "tag bounds 1\\.\\.11 do not match")
        path = self.mutated("series_2d_v41.msh",
                            [("1 10 1 10", "1 10 10 1")])
        self.assertBad(path, "tag bounds 10 > 1")
        path = self.mutated("series_2d_v41.msh",
                            [("6 18 1 18", "6 18 2 18")])
        self.assertBad(path, "tag bounds 2\\.\\.18 do not match")

    def test_entity_bounding_lists_validated(self):
        path = self.mutated("series_2d_v41.msh",
                            [("1 0 0 0 1 1 0 1 10 0",
                              "1 0 0 0 1 1 0 1 10 3")])
        self.assertBad(path, "malformed dimension 2 entity line")
        path = self.mutated("series_2d_v41.msh",
                            [("1 0 0 0 0 1 0 1 1 0", "1 0 0 0 0 1 0 1 1")])
        self.assertBad(path, "lacks its bounding point count")
        path = self.mutated("multiblock_v41.msh",
                            [("1 0 0 0 0", "1 0 0 0 0 5")])
        self.assertBad(path, "malformed point entity line")

    def test_colliding_physical_names_rejected(self):
        # A quoted name equal to another group's numeric tag must not
        # silently merge the two groups.
        path = self.mutated("series_2d_v41.msh", [
            ("$PhysicalNames\n6", "$PhysicalNames\n5"),
            ('1 1 "left"', '1 1 "4"'),
            ('1 4 "top"\n', ''),
        ])
        self.assertBad(path, "physical name '4' .*tags \\[1, 4\\]")
        # Two distinct tags sharing one quoted name.
        path = self.mutated("series_2d_v41.msh",
                            [('1 3 "bottom"', '1 3 "left"')])
        self.assertBad(path, "physical name 'left' .*tags \\[1, 3\\]")
        # The same collision for cell groups.
        path = self.mutated("series_2d_v41.msh",
                            [('2 20 "soft"', '2 20 "stiff"')])
        self.assertBad(path, "physical name 'stiff' .*tags \\[10, 20\\]")


if __name__ == "__main__":
    unittest.main()
