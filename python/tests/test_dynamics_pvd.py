"""ParaView PVD/VTU time-series export for 2D and 3D transient dynamics."""

import dataclasses
import os
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402


def _mesh_2d():
    mesh = catory.rectangle(1.0, 0.1, 2, 1)
    fixed = [(node, "y") for node in range(len(mesh.points))]
    fixed += [(node, "x") for node, (x, _) in enumerate(mesh.points)
              if abs(x) <= 1e-15]
    return mesh, fixed


def _mesh_3d():
    mesh = catory.box(1.0, 0.1, 0.1, 1, 1, 1)
    xmin = set(mesh.nodes("xmin"))
    fixed = []
    for node in range(len(mesh.points)):
        fixed.extend(((node, "y"), (node, "z")))
        if node in xmin:
            fixed.append((node, "x"))
    return mesh, fixed


def _result_2d(mesh, fixed):
    return catory.solve_transient_2d(
        mesh, young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
        thickness_m=0.02, fixed_dofs=fixed, dt_s=1e-6, n_steps=2,
        nodal_forces={(2, "x"): 10.0})


def _result_3d(mesh, fixed):
    return catory.solve_transient_3d(
        mesh, young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
        fixed_dofs=fixed, dt_s=1e-6, n_steps=2,
        nodal_forces={(4, "x"): 10.0})


class DynamicsPVDExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh2, fixed2 = _mesh_2d()
        cls.result2 = _result_2d(cls.mesh2, fixed2)
        cls.mesh3, fixed3 = _mesh_3d()
        cls.result3 = _result_3d(cls.mesh3, fixed3)
        cls.cases = (
            ("2d", cls.result2, cls.mesh2),
            ("3d", cls.result3, cls.mesh3),
        )

    def check_export(self, result, mesh, groups=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "series.pvd"
            index = result.write_pvd(mesh, path, cell_groups=groups)
            self.assertEqual(index, path)
            self.assertTrue(path.is_file())
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            self.assertEqual(root.get("type"), "Collection")
            self.assertEqual(root.get("version"), "0.1")
            self.assertEqual(root.get("byte_order"), "LittleEndian")
            entries = root.findall("./Collection/DataSet")
            self.assertEqual(len(entries), len(result.steps))
            for entry, step in zip(entries, result.steps):
                with self.subTest(dim=mesh.dim, step=step.step):
                    self.assertEqual(entry.get("timestep"),
                                     repr(float(step.time_s)))
                    self.assertEqual(float(entry.get("timestep")), step.time_s)
                    self.assertEqual(entry.get("part"), "0")
                    self.assertEqual(entry.get("group"), "")
                    frame = path.parent / entry.get("file")
                    self.assertEqual(frame.parent.parent, path.parent)
                    self.assertTrue(
                        frame.parent.name.startswith(f"{path.stem}_vtu_"))
                    self.assertTrue(frame.is_file())
                    self.check_frame(frame, result, mesh, step, groups)

    def check_frame(self, frame, result, mesh, step, groups):
        root = ET.parse(frame).getroot()
        self.assertEqual(root.tag, "VTKFile")
        self.assertEqual(root.get("type"), "UnstructuredGrid")
        piece = root.find("./UnstructuredGrid/Piece")
        self.assertIsNotNone(piece)
        self.assertEqual(piece.get("NumberOfPoints"),
                         str(len(mesh.points)))
        self.assertEqual(piece.get("NumberOfCells"),
                         str(len(mesh.cells)))
        point_data = {
            array.get("Name"): array
            for array in piece.findall("./PointData/DataArray")
        }
        self.assertEqual(
            set(point_data),
            {"displacement_m", "velocity_m_s", "acceleration_m_s2"},
        )
        expected_fields = {
            "displacement_m": step.displacements,
            "velocity_m_s": step.velocities,
            "acceleration_m_s2": step.accelerations,
        }
        for name, rows in expected_fields.items():
            array = point_data[name]
            self.assertEqual(array.get("type"), "Float64")
            self.assertEqual(array.get("NumberOfComponents"), "3")
            self.assertEqual(
                [array.get(f"ComponentName{i}") for i in range(3)],
                ["X", "Y", "Z"],
            )
            flattened = []
            for row in rows:
                padded = tuple(row) + (0.0,) * (3 - len(row))
                flattened.extend(padded)
            got = list(map(float, array.text.split()))
            self.assertEqual(got, flattened)

        fields = {
            array.get("Name"): float(array.text)
            for array in root.findall(".//FieldData/DataArray")
        }
        self.assertEqual(
            set(fields),
            {"step", "time_s", "kinetic_energy_J",
             "strain_energy_J", "total_energy_J"},
        )
        self.assertEqual(fields["step"], float(step.step))
        self.assertEqual(fields["time_s"], step.time_s)
        self.assertEqual(fields["kinetic_energy_J"], step.kinetic_energy_J)
        self.assertEqual(fields["strain_energy_J"], step.strain_energy_J)
        self.assertEqual(fields["total_energy_J"], step.total_energy_J)

        cell_data = piece.find("./CellData")
        self.assertIsNotNone(cell_data)
        masks = {
            array.get("Name"): array
            for array in cell_data.findall("./DataArray")
        }
        expected_names = set()
        if groups:
            for name, group in groups.items():
                expected_names.add("group_" + name)
                self.assertIn("group_" + name, masks)
                array = masks["group_" + name]
                self.assertEqual(array.get("type"), "UInt8")
                expected = [
                    int(index in group.cells)
                    for index in range(len(mesh.cells))
                ]
                self.assertEqual(list(map(int, array.text.split())), expected)
        else:
            expected_names = set()
        self.assertEqual(set(masks), expected_names)

    def test_export_2d_and_3d_with_cell_groups(self):
        for label, result, mesh in self.cases:
            with self.subTest(case=label):
                groups = {
                    "first": mesh.cell_group([0]),
                    "even": mesh.cell_group(range(0, len(mesh.cells), 2)),
                }
                self.check_export(result, mesh, groups)

    def test_export_without_cell_groups(self):
        for label, result, mesh in self.cases:
            with self.subTest(case=label):
                self.check_export(result, mesh)

    def test_refuses_symlink_pvd_target(self):
        for label, result, mesh in self.cases:
            with self.subTest(case=label), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                keep = root / "keep.txt"
                keep.write_text("do not touch", encoding="utf-8")
                link = root / "series.pvd"
                link.symlink_to(keep)
                with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                    result.write_pvd(mesh, link)
                self.assertEqual(keep.read_text(encoding="utf-8"),
                                 "do not touch")
                self.assertEqual(sorted(path.name for path in root.iterdir()),
                                 ["keep.txt", "series.pvd"])

    def test_refuses_symlink_parent_directory(self):
        for label, result, mesh in self.cases:
            with self.subTest(case=label), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                real = root / "real"
                real.mkdir()
                linked = root / "linked"
                linked.symlink_to(real, target_is_directory=True)
                with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                    result.write_pvd(mesh, linked / "series.pvd")
                self.assertEqual(list(real.iterdir()), [])

    def test_refuses_dangling_symlink_pvd_target(self):
        for label, result, mesh in self.cases:
            with self.subTest(case=label), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                link = root / "series.pvd"
                link.symlink_to(root / "missing.pvd")
                with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                    result.write_pvd(mesh, link)
                self.assertEqual(
                    sorted(entry.name for entry in root.iterdir()),
                    ["series.pvd"])

    def test_refuses_heavy_lock_collision(self):
        lock = Path("/tmp/catory-heavy.lock")
        for label, result, mesh in self.cases:
            for target in (
                lock,
                Path("/tmp/./catory-heavy.lock"),
                lock / "series.pvd",
            ):
                with self.subTest(case=label, target=target):
                    with self.assertRaisesRegex(catory.ModelError, "lock"):
                        result.write_pvd(mesh, target)

    def test_refuses_invalid_mesh(self):
        wrong_size_2d = catory.rectangle(1.0, 0.1, 1, 1)
        wrong_size_3d = catory.box(1.0, 0.1, 0.1, 2, 1, 1)
        invalid = (
            ("2d", self.result2, (
                catory.box(1.0, 0.1, 0.1, 1, 1, 1),
                wrong_size_2d,
                "mesh",
                None,
                object(),
            )),
            ("3d", self.result3, (
                catory.rectangle(1.0, 0.1, 2, 1),
                wrong_size_3d,
                "mesh",
                None,
                object(),
            )),
        )
        for label, result, meshes in invalid:
            for mesh in meshes:
                with self.subTest(case=label, mesh=type(mesh).__name__), \
                        tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "series.pvd"
                    with self.assertRaises(catory.ModelError):
                        result.write_pvd(mesh, path)
                    self.assertFalse(path.exists())
                    self.assertEqual(list(Path(folder).iterdir()), [])

    def test_astra_regressions_isolation_atomicity_paths_chronology_geometry_group(self):
        # 1. Two collections in the same folder never collide.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a_pvd = root / "a.pvd"
            b_pvd = root / "b.pvd"
            self.result2.write_pvd(self.mesh2, a_pvd)
            self.result3.write_pvd(self.mesh3, b_pvd)
            a_counts = [
                int(ET.parse(root / ds.get("file")).find(".//Piece").get("NumberOfPoints"))
                for ds in ET.parse(a_pvd).findall("./Collection/DataSet")
            ]
            b_counts = [
                int(ET.parse(root / ds.get("file")).find(".//Piece").get("NumberOfPoints"))
                for ds in ET.parse(b_pvd).findall("./Collection/DataSet")
            ]
            self.assertEqual(a_counts, [6, 6, 6])
            self.assertEqual(b_counts, [8, 8, 8])

            # 2. Failed atomic replace on overwrite keeps existing a.pvd intact
            #    and cleans up the staging directory.
            before_entries = set(p.name for p in root.iterdir())
            with mock.patch("os.replace", side_effect=OSError("simulated failure")):
                with self.assertRaises(OSError):
                    self.result2.write_pvd(self.mesh2, a_pvd)
            self.assertEqual(set(p.name for p in root.iterdir()), before_entries)
            after_counts = [
                int(ET.parse(root / ds.get("file")).find(".//Piece").get("NumberOfPoints"))
                for ds in ET.parse(a_pvd).findall("./Collection/DataSet")
            ]
            self.assertEqual(after_counts, [6, 6, 6])

            # 3. Invalid paths raise ModelError without side effects.
            for bad_path in ("", "   ", root, root / "missing_dir" / "x.pvd", str(root) + "/"):
                with self.assertRaises(catory.ModelError):
                    self.result2.write_pvd(self.mesh2, bad_path)

            # 4. Non-increasing or negative chronology raises OutputError.
            for bad_times in ((0.0, -1.0, 2e-6), (0.0, 0.0, 2e-6)):
                bad_steps = tuple(
                    dataclasses.replace(s, time_s=t)
                    for s, t in zip(self.result2.steps, bad_times)
                )
                bad_res = dataclasses.replace(self.result2, steps=bad_steps)
                with self.assertRaises(catory.OutputError):
                    bad_res.write_pvd(self.mesh2, root / "bad_time.pvd")

            # 5. Incompatible scaled geometry raises ModelError.
            scaled_mesh = catory.rectangle(2.0, 0.2, 2, 1)
            with self.assertRaisesRegex(catory.ModelError, "geometry"):
                self.result2.write_pvd(scaled_mesh, root / "wrong_geom.pvd")

            # 6. Mutated CellGroup with 10**5000 raises OutputError (never ValueError).
            grp = self.mesh2.cell_group([0])
            object.__setattr__(grp, "_cells", (10**5000,))
            with self.assertRaises(catory.OutputError):
                self.result2.write_pvd(
                    self.mesh2, root / "bad_grp.pvd", cell_groups={"g": grp})


if __name__ == "__main__":
    unittest.main()
