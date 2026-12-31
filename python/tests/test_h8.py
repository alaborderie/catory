"""Linear H8 3D elasticity: exact patch tests, cantilever, refusals, VTU."""

import dataclasses
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.h8 import (H8Result, MeshH8, _matvec, _scaled_relative_residual,
                       box_h8, solve_h8)  # noqa: E402

_FACES = (
    (0, 3, 2, 1),  # zeta = -1
    (4, 5, 6, 7),  # zeta = +1
    (0, 1, 5, 4),  # eta = -1
    (3, 7, 6, 2),  # eta = +1
    (0, 4, 7, 3),  # xi = -1
    (1, 2, 6, 5),  # xi = +1
)
_GAUSS3 = (-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0))


def _face_shape(s, t):
    n = (
        (1.0 - s) * (1.0 - t) / 4.0,
        (1.0 + s) * (1.0 - t) / 4.0,
        (1.0 + s) * (1.0 + t) / 4.0,
        (1.0 - s) * (1.0 + t) / 4.0,
    )
    dn_ds = (-(1.0 - t) / 4.0, (1.0 - t) / 4.0,
             (1.0 + t) / 4.0, -(1.0 + t) / 4.0)
    dn_dt = (-(1.0 - s) / 4.0, -(1.0 + s) / 4.0,
             (1.0 + s) / 4.0, (1.0 - s) / 4.0)
    return n, dn_ds, dn_dt


def _lateral_traction_forces(mesh, free_nodes, sigma):
    """Consistent nodal forces of constant stress on exterior lateral faces."""
    forces = {node: [0.0, 0.0, 0.0] for node in free_nodes}
    face_owners = {}
    for cell_index, cell in enumerate(mesh.cells):
        for face in _FACES:
            face_nodes = tuple(cell[k] for k in face)
            key = tuple(sorted(face_nodes))
            face_owners.setdefault(key, []).append((cell_index, face))
    for entries in face_owners.values():
        if len(entries) != 1:
            continue
        cell_index, face = entries[0]
        cell = mesh.cells[cell_index]
        face_nodes = tuple(cell[k] for k in face)
        if not any(node in forces for node in face_nodes):
            continue
        corners = [mesh.points[node] for node in face_nodes]
        element_centre = [
            sum(mesh.points[node][axis] for node in cell) / 8.0
            for axis in range(3)]
        face_centre = [
            sum(corner[axis] for corner in corners) / 4.0
            for axis in range(3)]
        outward = [face_centre[axis] - element_centre[axis]
                   for axis in range(3)]
        for s in _GAUSS3:
            for t in _GAUSS3:
                shape, dn_ds, dn_dt = _face_shape(s, t)
                dr_ds = [sum(dn_ds[k] * corners[k][axis]
                             for k in range(4)) for axis in range(3)]
                dr_dt = [sum(dn_dt[k] * corners[k][axis]
                             for k in range(4)) for axis in range(3)]
                cross = [
                    dr_ds[1] * dr_dt[2] - dr_ds[2] * dr_dt[1],
                    dr_ds[2] * dr_dt[0] - dr_ds[0] * dr_dt[2],
                    dr_ds[0] * dr_dt[1] - dr_ds[1] * dr_dt[0],
                ]
                if sum(cross[axis] * outward[axis]
                       for axis in range(3)) < 0.0:
                    cross = [-value for value in cross]
                traction = [
                    sum(sigma[a][b] * cross[b] for b in range(3))
                    for a in range(3)]
                weight = ((8.0 / 9.0 if s == 0.0 else 5.0 / 9.0)
                          * (8.0 / 9.0 if t == 0.0 else 5.0 / 9.0))
                for k, node in enumerate(face_nodes):
                    if node in forces:
                        for axis in range(3):
                            forces[node][axis] += (
                                weight * shape[k] * traction[axis])
    result = {}
    for node, vector in forces.items():
        for axis, name in enumerate(("x", "y", "z")):
            if vector[axis] != 0.0:
                result[(node, name)] = vector[axis]
    return result


class MeshGeneration(unittest.TestCase):
    def test_box_h8_counts_order_and_cell_type(self):
        mesh = box_h8(2.0, 1.0, 1.5, 2, 1, 3)
        self.assertIsInstance(mesh, MeshH8)
        self.assertEqual(len(mesh.points), 3 * 2 * 4)
        self.assertEqual(len(mesh.cells), 2 * 1 * 3)
        self.assertEqual(mesh.points[0], (0.0, 0.0, 0.0))
        self.assertEqual(mesh.points[-1], (2.0, 1.0, 1.5))
        unit = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        self.assertEqual(unit.cells, ((0, 1, 3, 2, 4, 5, 7, 6),))
        # Bottom face counter-clockwise seen from +z, top face directly above.
        for cell in mesh.cells:
            bottom = [mesh.points[node] for node in cell[:4]]
            top = [mesh.points[node] for node in cell[4:]]
            for k in range(4):
                self.assertAlmostEqual(top[k][0], bottom[k][0], places=15)
                self.assertAlmostEqual(top[k][1], bottom[k][1], places=15)
                self.assertGreater(top[k][2], bottom[k][2])
            p0, p1, p2 = bottom[0], bottom[1], bottom[2]
            area2 = ((p1[0] - p0[0]) * (p2[1] - p0[1])
                     - (p2[0] - p0[0]) * (p1[1] - p0[1]))
            self.assertGreater(area2, 0.0)

    def test_box_h8_refuses_invalid_dimensions(self):
        huge = 10 ** 5000
        for args in (
            (0.0, 1.0, 1.0, 1, 1, 1),
            (-1.0, 1.0, 1.0, 1, 1, 1),
            (1.0, float("nan"), 1.0, 1, 1, 1),
            (1.0, float("inf"), 1.0, 1, 1, 1),
            (1.0, 1.0, True, 1, 1, 1),
            (huge, 1.0, 1.0, 1, 1, 1),
            (1.0, 1.0, 1.0, 0, 1, 1),
            (1.0, 1.0, 1.0, 1, -1, 1),
            (1.0, 1.0, 1.0, 1, 1, 1.5),
            (1.0, 1.0, 1.0, True, 1, 1),
            (1.0, 1.0, 1.0, huge, 1, 1),
        ):
            with self.subTest(args=args if args[0] != huge else "huge"):
                with self.assertRaises(catory.ModelError) as caught:
                    box_h8(*args)
                self.assertLess(len(str(caught.exception)), 500)


class LinearPatchTest(unittest.TestCase):
    """Distorted two-element H8 patch with a general 3D linear field."""

    E = 1000.0
    nu = 0.3
    strain = 1e-5

    def test_general_linear_field_is_exact_on_distorted_patch(self):
        eps = self.strain
        ux_exact = lambda x, y, z: eps * (x + 0.5 * y + 0.2 * z)
        uy_exact = lambda x, y, z: eps * (0.3 * x - 0.2 * y + 0.4 * z)
        uz_exact = lambda x, y, z: eps * (0.1 * x - 0.25 * y + 0.15 * z)

        mesh = box_h8(2.0, 1.0, 1.0, 2, 1, 1)
        points = list(mesh.points)
        # Distort a shared interior-plane node at x = 1 in all three axes.
        shared = [i for i, (x, y, z) in enumerate(points)
                  if abs(x - 1.0) <= 1e-12 and y == 0.0 and z == 0.0]
        self.assertEqual(len(shared), 1)
        moved = shared[0]
        points[moved] = (1.08, 0.06, 0.04)
        mesh = MeshH8(points=tuple(points), cells=mesh.cells)

        fixed = {}
        free = []
        for index, (x, y, z) in enumerate(mesh.points):
            if abs(x) <= 1e-12 or abs(x - 2.0) <= 1e-12:
                fixed[(index, "x")] = ux_exact(x, y, z)
                fixed[(index, "y")] = uy_exact(x, y, z)
                fixed[(index, "z")] = uz_exact(x, y, z)
            else:
                free.append(index)
        self.assertIn(moved, free)
        self.assertEqual(len(free), 4)

        exx = eps
        eyy = -0.2 * eps
        ezz = 0.15 * eps
        gamma_xy = 0.8 * eps
        gamma_yz = 0.15 * eps
        gamma_zx = 0.3 * eps
        factor = self.E / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
        c11 = factor * (1.0 - self.nu)
        c12 = factor * self.nu
        c44 = self.E / (2.0 * (1.0 + self.nu))
        exact_stress = (
            c11 * exx + c12 * (eyy + ezz),
            c11 * eyy + c12 * (exx + ezz),
            c11 * ezz + c12 * (exx + eyy),
            c44 * gamma_xy,
            c44 * gamma_yz,
            c44 * gamma_zx,
        )
        self.assertTrue(all(abs(value) > 1e-6 for value in exact_stress))
        sigma = (
            (exact_stress[0], exact_stress[3], exact_stress[5]),
            (exact_stress[3], exact_stress[1], exact_stress[4]),
            (exact_stress[5], exact_stress[4], exact_stress[2]),
        )
        forces = _lateral_traction_forces(mesh, free, sigma)
        result = solve_h8(
            mesh, young_Pa=self.E, poisson=self.nu,
            fixed_dofs=fixed, nodal_forces=forces)

        self.assertEqual(result.n_free_dofs, 3 * len(free))
        self.assertLess(result.relative_residual, 1e-12)
        for name, value in (
                ("sum_fx_N", result.sum_fx_N),
                ("sum_fy_N", result.sum_fy_N),
                ("sum_fz_N", result.sum_fz_N),
                ("sum_mx_Nm", result.sum_mx_Nm),
                ("sum_my_Nm", result.sum_my_Nm),
                ("sum_mz_Nm", result.sum_mz_Nm)):
            self.assertLess(abs(value), 1e-11, name)
        for index in free:
            x, y, z = mesh.points[index]
            exact = (ux_exact(x, y, z), uy_exact(x, y, z),
                     uz_exact(x, y, z))
            for component in range(3):
                self.assertLess(
                    abs(result.displacements[index][component]
                        - exact[component]), 1e-12)
        self.assertEqual(result.n_elements, 2)
        for stresses in result.element_stresses_Pa:
            for component in range(6):
                self.assertLess(
                    abs(stresses[component] - exact_stress[component]),
                    1e-12, f"stress component {component}")


class UniaxialTension(unittest.TestCase):
    def test_3d_traction_with_poisson_contraction(self):
        young = 1000.0
        nu = 0.3
        sigma = 1.0
        mesh = box_h8(1.0, 1.0, 1.0, 2, 2, 2)
        fixed = {}
        interior = []
        for index, (x, y, z) in enumerate(mesh.points):
            on_boundary = any(
                abs(value) <= 1e-12 or abs(value - 1.0) <= 1e-12
                for value in (x, y, z))
            ux = sigma * x / young
            uy = -nu * sigma * y / young
            uz = -nu * sigma * z / young
            if on_boundary:
                fixed[(index, "x")] = ux
                fixed[(index, "y")] = uy
                fixed[(index, "z")] = uz
            else:
                interior.append(index)
        self.assertEqual(len(interior), 1)
        result = solve_h8(
            mesh, young_Pa=young, poisson=nu, fixed_dofs=fixed)
        self.assertEqual(result.n_free_dofs, 3)
        self.assertLess(result.relative_residual, 1e-12)
        for name, value in (
                ("sum_fx_N", result.sum_fx_N),
                ("sum_fy_N", result.sum_fy_N),
                ("sum_fz_N", result.sum_fz_N),
                ("sum_mx_Nm", result.sum_mx_Nm),
                ("sum_my_Nm", result.sum_my_Nm),
                ("sum_mz_Nm", result.sum_mz_Nm)):
            self.assertLess(abs(value), 1e-11, name)
        for index, (x, y, z) in enumerate(mesh.points):
            expected = (sigma * x / young,
                        -nu * sigma * y / young,
                        -nu * sigma * z / young)
            for component in range(3):
                self.assertLess(
                    abs(result.displacements[index][component]
                        - expected[component]), 1e-12)
        for stresses in result.element_stresses_Pa:
            sxx, syy, szz, sxy, syz, szx, von_mises = stresses
            self.assertLess(abs(sxx - sigma), 1e-12)
            self.assertLess(abs(syy), 1e-12)
            self.assertLess(abs(szz), 1e-12)
            self.assertLess(abs(sxy), 1e-12)
            self.assertLess(abs(syz), 1e-12)
            self.assertLess(abs(szx), 1e-12)
            self.assertLess(abs(von_mises - sigma), 1e-12)


class CantileverH8(unittest.TestCase):
    length = 2.0
    width = 0.2
    height = 0.2
    young = 210e9
    poisson = 0.3
    load = 1.0  # N downward in -y at the free end

    def _run(self, nx):
        mesh = box_h8(
            self.length, self.height, self.width, nx, 1, 1)
        fixed = {
            (index, axis): 0.0
            for index, (x, y, z) in enumerate(mesh.points)
            if abs(x) <= 1e-12 for axis in ("x", "y", "z")}
        tip = [index for index, (x, y, z) in enumerate(mesh.points)
               if abs(x - self.length) <= 1e-12]
        self.assertEqual(len(tip), 4)
        forces = {(node, "y"): -self.load / len(tip) for node in tip}
        result = solve_h8(
            mesh, young_Pa=self.young, poisson=self.poisson,
            fixed_dofs=fixed, nodal_forces=forces)
        deflection = abs(
            sum(result.displacements[node][1] for node in tip)
            / len(tip))
        return deflection, result, tip

    def _timoshenko(self):
        area = self.height * self.width
        inertia = self.width * self.height ** 3 / 12.0
        shear_modulus = self.young / (2.0 * (1.0 + self.poisson))
        bending = self.load * self.length ** 3 / (
            3.0 * self.young * inertia)
        shear = self.load * self.length / (
            (5.0 / 6.0) * shear_modulus * area)
        return bending + shear

    def test_refinement_converges_monotonically_towards_timoshenko(self):
        deflection4, result4, tip4 = self._run(4)
        deflection8, result8, tip8 = self._run(8)
        timoshenko = self._timoshenko()
        # Both meshes must be below Timoshenko (shear locking) and approach it.
        self.assertLess(deflection4, timoshenko)
        self.assertLess(deflection8, timoshenko)
        self.assertGreater(deflection8, deflection4)
        self.assertLess(
            abs(deflection8 / timoshenko - 1.0),
            abs(deflection4 / timoshenko - 1.0))
        for result in (result4, result8):
            self.assertLess(result.relative_residual, 1e-12)
            for name, value in (
                    ("sum_fx_N", result.sum_fx_N),
                    ("sum_fy_N", result.sum_fy_N),
                    ("sum_fz_N", result.sum_fz_N),
                    ("sum_mx_Nm", result.sum_mx_Nm),
                    ("sum_my_Nm", result.sum_my_Nm),
                    ("sum_mz_Nm", result.sum_mz_Nm)):
                self.assertLess(abs(value), 1e-11, name)
        # The clamped reactions balance the applied shear force.
        mesh4 = box_h8(
            self.length, self.height, self.width, 4, 1, 1)
        reaction_fy = sum(row[1] for row in result4.reactions)
        self.assertLess(
            abs(reaction_fy - self.load), 1e-8 * self.load)
        self.assertEqual(result4.n_free_dofs, 3 * (
            len(mesh4.points) - 4))
        self.assertEqual(len(tip4), len(tip8))


class JsonAndVtu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = box_h8(1.0, 1.0, 1.0, 2, 1, 1)
        left = [index for index, (x, y, z) in enumerate(cls.mesh.points)
                if abs(x) <= 1e-12]
        fixed = [(node, axis) for node in left
                 for axis in ("x", "y", "z")]
        right = [index for index, (x, y, z) in enumerate(cls.mesh.points)
                 if abs(x - 1.0) <= 1e-12]
        cls.result = solve_h8(
            cls.mesh, young_Pa=210e9, poisson=0.3,
            fixed_dofs=fixed, nodal_forces={(right[0], "y"): -10.0})

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()
        self.assertIsInstance(self.result, H8Result)

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(
            set(decoded),
            {"displacements", "reactions", "element_stresses_Pa",
             "n_nodes", "n_elements", "n_free_dofs", "relative_residual",
             "sum_fx_N", "sum_fy_N", "sum_fz_N",
             "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"})
        self.assertEqual(len(decoded["displacements"]), self.result.n_nodes)
        self.assertEqual(len(decoded["reactions"]), self.result.n_nodes)
        self.assertEqual(
            len(decoded["element_stresses_Pa"]), self.result.n_elements)
        self.assertTrue(all(
            len(row) == 3 for row in decoded["displacements"]))
        self.assertTrue(all(
            len(row) == 7 for row in decoded["element_stresses_Pa"]))
        self.assertEqual(decoded["n_nodes"], self.result.n_nodes)
        self.assertEqual(decoded["n_elements"], self.result.n_elements)
        self.assertEqual(decoded["n_free_dofs"], self.result.n_free_dofs)

    def test_write_vtu_type_12_and_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "h8.vtu"
            self.result.write_vtu(self.mesh, path)
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            self.assertEqual(root.attrib["type"], "UnstructuredGrid")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertEqual(piece.attrib["NumberOfPoints"],
                             str(self.result.n_nodes))
            self.assertEqual(piece.attrib["NumberOfCells"],
                             str(self.result.n_elements))
            arrays = {node.attrib["Name"]: node
                      for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(arrays["types"].text.split(),
                             ["12"] * self.result.n_elements)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(8 * (i + 1)) for i in range(self.result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(len(connectivity), 8 * self.result.n_elements)
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in self.mesh.cells for node in cell))
            points = piece.find("./Points/DataArray")
            self.assertEqual(len(points.text.split()), 3 * self.result.n_nodes)
            point_names = {
                node.attrib["Name"]
                for node in piece.findall("./PointData/DataArray")}
            self.assertEqual(point_names, {"displacement_m", "reaction_N"})
            cell_names = {
                node.attrib["Name"]
                for node in piece.findall("./CellData/DataArray")}
            self.assertEqual(cell_names, {"stress_Pa", "von_mises_Pa"})
            stress = next(
                node for node in piece.findall("./CellData/DataArray")
                if node.attrib["Name"] == "stress_Pa")
            self.assertEqual(stress.attrib["NumberOfComponents"], "6")

    def test_write_vtu_refuses_symlinks_on_path_and_parents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real_file = root / "keep.txt"
            real_file.write_text("do not touch", encoding="utf-8")
            link = root / "out.vtu"
            link.symlink_to(real_file)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, link)
            self.assertEqual(real_file.read_text(encoding="utf-8"),
                             "do not touch")

            real_dir = root / "real"
            real_dir.mkdir()
            linked_dir = root / "linked"
            linked_dir.symlink_to(real_dir)
            parent_path = linked_dir / "out.vtu"
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, parent_path)
            self.assertFalse((real_dir / "out.vtu").exists())

        with self.assertRaises(catory.ModelError):
            self.result.write_vtu(
                box_h8(1.0, 1.0, 1.0, 1, 1, 1),
                Path(tempfile.gettempdir()) / "unused_h8.vtu")


class Refusals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = box_h8(1.0, 1.0, 1.0, 2, 1, 1)
        cls.left = [index for index, (x, y, z) in enumerate(cls.mesh.points)
                    if abs(x) <= 1e-12]
        cls.fixed = [(node, axis) for node in cls.left
                     for axis in ("x", "y", "z")]
        cls.base = {
            "young_Pa": 210e9,
            "poisson": 0.3,
            "fixed_dofs": cls.fixed,
        }

    def test_huge_integers_raise_model_error_without_huge_message(self):
        huge = 10 ** 5000
        for key in ("young_Pa", "poisson"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_h8(self.mesh, **dict(self.base, **{key: huge}))
                self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="fixed_displacement"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_h8(self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): huge}))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="nodal_force"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_h8(self.mesh, **dict(
                    self.base, nodal_forces={(0, "y"): huge}))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="node_index"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_h8(self.mesh, **dict(
                    self.base, fixed_dofs={(huge, "x"): 0.0}))
            self.assertLess(len(str(caught.exception)), 500)

    def test_material_and_geometry_guardrails(self):
        for key, value in (
                ("young_Pa", 0.0), ("young_Pa", -1.0),
                ("young_Pa", float("nan")), ("young_Pa", float("inf")),
                ("young_Pa", True), ("young_Pa", "210e9"),
                ("poisson", float("nan")), ("poisson", float("inf")),
                ("poisson", True), ("poisson", "0.3")):
            with self.subTest(key=key, value=value):
                with self.assertRaises(catory.ModelError):
                    solve_h8(self.mesh, **dict(self.base, **{key: value}))
        for bad_nu in (
                math.nextafter(0.5, 0.0),
                math.nextafter(-1.0, 0.0),
                0.5, -1.0):
            with self.subTest(poisson=bad_nu):
                with self.assertRaisesRegex(
                        catory.ModelError, "singular limits"):
                    solve_h8(
                        self.mesh, **dict(self.base, poisson=bad_nu))

    def test_degenerate_inverted_and_concave_elements_refused(self):
        unit = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        collapsed = MeshH8(
            points=tuple((x, y, 0.0) for x, y, z in unit.points),
            cells=unit.cells)
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted"):
            solve_h8(collapsed, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=[(0, "x")])
        points = list(unit.points)
        points[0] = (2.0, 0.0, 0.0)  # negative corner Jacobian at node 0
        inverted = MeshH8(points=tuple(points), cells=unit.cells)
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted"):
            solve_h8(inverted, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=[(0, "x")])
        with self.assertRaises(catory.ModelError):
            solve_h8(object(), young_Pa=1e6, poisson=0.3,
                     fixed_dofs=self.fixed)

    def test_mechanisms_and_free_dof_limits(self):
        unit = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaisesRegex(
                catory.ModelError, "definite|mechanism|rigid"):
            solve_h8(unit, young_Pa=210e9, poisson=0.3)
        with self.assertRaisesRegex(
                catory.ModelError, "definite|mechanism|rigid"):
            solve_h8(unit, young_Pa=210e9, poisson=0.3,
                     fixed_dofs=[(0, "x"), (0, "y"), (0, "z"),
                                 (1, "y"), (1, "z")])
        all_fixed = {
            (node, axis): 0.0
            for node in range(len(unit.points))
            for axis in ("x", "y", "z")
        }
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_h8(unit, young_Pa=210e9, poisson=0.3,
                     fixed_dofs=all_fixed)

        big = box_h8(1.0, 1.0, 1.0, 8, 4, 4)
        with self.assertRaisesRegex(catory.ModelError, "360"):
            solve_h8(big, young_Pa=210e9, poisson=0.3)

    def test_matvec_residual_and_equilibrium_overflow_guards(self):
        # _matvec never leaks ValueError/OverflowError.
        with self.assertRaises(catory.SolveFailed):
            _matvec([[1e308, 1e308]], [2.0, -2.0])
        with self.assertRaises(catory.SolveFailed):
            _matvec([[1e308]], [2.0])
        # Normalised residual handles values near f64 max without overflow.
        self.assertEqual(
            _scaled_relative_residual([1e308], [1e308]), 0.0)
        value = _scaled_relative_residual(
            [1e308, -1e308], [1e308, 1e308])
        self.assertTrue(math.isfinite(value))
        self.assertGreater(value, 0.0)

        unit = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        x0 = [index for index, (x, y, z) in enumerate(unit.points)
              if x == 0.0]
        x1 = [index for index, (x, y, z) in enumerate(unit.points)
              if x == 1.0]
        fixed = [(node, axis) for node in x0
                 for axis in ("x", "y", "z")]
        # Tiny stiffness with a huge force overflows the solution/matvec.
        with self.assertRaises(catory.SolveFailed):
            solve_h8(
                unit, young_Pa=1e-170, poisson=0.3,
                fixed_dofs=fixed,
                nodal_forces={(x1[0], "x"): 1e140})
        # Force near f64 max must fail instead of reporting a false zero residual.
        with self.assertRaises(catory.SolveFailed):
            solve_h8(
                unit, young_Pa=10.0, poisson=0.3,
                fixed_dofs=fixed,
                nodal_forces={(x1[0], "x"): 9e307})

    def test_von_mises_extreme_scales(self):
        unit = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        x0 = [index for index, (x, y, z) in enumerate(unit.points)
              if x == 0.0]
        x1 = [index for index, (x, y, z) in enumerate(unit.points)
              if x == 1.0]
        fixed = [(node, axis) for node in x0
                 for axis in ("x", "y", "z")]
        tiny = solve_h8(
            unit, young_Pa=1e-170, poisson=0.0,
            fixed_dofs=fixed,
            nodal_forces={(node, "x"): 1e-170 / len(x1)
                          for node in x1})
        self.assertGreater(tiny.element_stresses_Pa[0][6], 0.0)
        self.assertTrue(math.isfinite(tiny.element_stresses_Pa[0][6]))
        huge = solve_h8(
            unit, young_Pa=1.0, poisson=0.0,
            fixed_dofs=fixed,
            nodal_forces={(node, "x"): 1e160 / len(x1)
                          for node in x1})
        self.assertTrue(math.isfinite(huge.element_stresses_Pa[0][6]))
        self.assertGreater(huge.element_stresses_Pa[0][6], 1e159)

    def test_astra_regressions_rigid_mode_strain_overflow_huge_int_subnormal(self):
        # 1. Rigid-body rotation around X axis must be refused at any E.
        m_rot = box_h8(1.0, 0.1, 1.0, 1, 1, 1)
        collinear_fixed = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
        for E in (1.0, 1e-170):
            with self.assertRaisesRegex(catory.ModelError, "rigid-body"):
                solve_h8(
                    m_rot, young_Pa=E, poisson=0.3,
                    fixed_dofs=collinear_fixed,
                    nodal_forces={(7, 0): E})

        # 2. Extreme prescribed displacements overflowing strain fsum -> SolveFailed.
        for L, sign in ((1.0, -1), (0.1, 1)):
            m_ov = box_h8(L, 1.0, 1.0, 1, 1, 1)
            u_ov = {
                (i, a): ((1 if x else sign) * 1.5e308 if a == 0 else 0.0)
                for i, (x, _y, _z) in enumerate(m_ov.points)
                for a in range(3)
                if (i, a) != (7, 2)
            }
            with self.assertRaises(catory.SolveFailed):
                solve_h8(m_ov, young_Pa=1e-170, poisson=0.0, fixed_dofs=u_ov)

        # 3. Huge negative int in box_h8 -> ModelError (never ValueError).
        with self.assertRaises(catory.ModelError):
            box_h8(1.0, 1.0, 1.0, -(10**5000), 1, 1)

        # 4. Subnormal load 1e-310 must not overflow residual scaling.
        unit = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        fixed_all_but_one = [
            (i, a) for i in range(8) for a in range(3)
            if (i, a) != (7, 0)]
        sub = solve_h8(
            unit, young_Pa=1e-170, poisson=0.25,
            fixed_dofs=fixed_all_but_one,
            nodal_forces={(7, 0): 1e-310})
        self.assertTrue(math.isfinite(sub.relative_residual))
        self.assertLessEqual(sub.relative_residual, 1e-10)
        self.assertEqual(
            catory.h8._scaled_relative_residual([1e-310], [1e-310]), 0.0)


if __name__ == "__main__":
    unittest.main()
