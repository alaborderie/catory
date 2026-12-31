"""Bilinear Q4 plane elasticity: patch test, uniaxial, cantilever, refusals."""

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
from catory.q4 import MeshQ4, Q4Result, rectangle_q4, solve_q4  # noqa: E402


def _solve_t3_cst(mesh, young, poisson, fixed, forces):
    """Independent small plane-stress CST reference for the T3 comparison."""
    free_map = {}
    for node in range(len(mesh.points)):
        for axis in (0, 1):
            if (node, axis) not in fixed:
                free_map[(node, axis)] = len(free_map)
    n = len(free_map)
    K = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    for dof, value in forces.items():
        index = free_map.get(dof)
        if index is not None:
            rhs[index] += value
    c = young / (1.0 - poisson * poisson)
    D = ((c, c * poisson, 0.0),
         (c * poisson, c, 0.0),
         (0.0, 0.0, c * (1.0 - poisson) / 2.0))
    for cell in mesh.cells:
        (x1, y1), (x2, y2), (x3, y3) = [mesh.points[i] for i in cell]
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = area2 / 2.0
        b = [y2 - y3, y3 - y1, y1 - y2]
        cc = [x3 - x2, x1 - x3, x2 - x1]
        B = [[0.0] * 6 for _ in range(3)]
        for k in range(3):
            B[0][2 * k] = b[k] / area2
            B[1][2 * k + 1] = cc[k] / area2
            B[2][2 * k] = cc[k] / area2
            B[2][2 * k + 1] = b[k] / area2
        DB = [[sum(D[r][k] * B[k][j] for k in range(3)) for j in range(6)]
              for r in range(3)]
        Ke = [[area * sum(B[r][i] * DB[r][j] for r in range(3))
               for j in range(6)] for i in range(6)]
        dofs = []
        for node in cell:
            dofs += [free_map.get((node, 0), -1), free_map.get((node, 1), -1)]
        for i in range(6):
            gi = dofs[i]
            if gi < 0:
                continue
            for j in range(6):
                gj = dofs[j]
                if gj >= 0:
                    K[gi][gj] += Ke[i][j]
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            value = K[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(value) if i == j else value / L[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (rhs[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x, free_map


def _distorted_mesh():
    points = (
        (0.0, 0.0), (1.1, 0.05), (2.0, 0.0),
        (0.08, 0.45), (1.05, 0.55), (1.95, 0.5),
        (0.0, 1.0), (0.9, 0.95), (2.0, 1.0),
    )
    return MeshQ4(
        points=points,
        cells=((0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)),
    )


class MeshQ4Tests(unittest.TestCase):
    def test_rectangle_layout_and_counter_clockwise_quads(self):
        mesh = rectangle_q4(2.0, 1.0, 2, 1)
        self.assertIsInstance(mesh, MeshQ4)
        self.assertEqual(mesh.points, (
            (0.0, 0.0), (1.0, 0.0), (2.0, 0.0),
            (0.0, 1.0), (1.0, 1.0), (2.0, 1.0),
        ))
        self.assertEqual(mesh.cells, ((0, 1, 4, 3), (1, 2, 5, 4)))
        for cell in mesh.cells:
            coords = [mesh.points[node] for node in cell]
            area2 = sum(
                coords[k][0] * coords[(k + 1) % 4][1]
                - coords[(k + 1) % 4][0] * coords[k][1]
                for k in range(4))
            self.assertGreater(area2, 0.0)

    def test_input_mesh_is_never_mutated(self):
        mesh = rectangle_q4(1.0, 1.0, 2, 1)
        points_before = tuple(mesh.points)
        cells_before = tuple(mesh.cells)
        result = solve_q4(
            mesh, young_Pa=210e9, poisson=0.3,
            fixed_dofs=[(0, "x"), (0, "y"), (3, "x")],
            nodal_forces={(2, "y"): -10.0})
        self.assertEqual(mesh.points, points_before)
        self.assertEqual(mesh.cells, cells_before)
        self.assertIsInstance(result, Q4Result)

    def test_rectangle_validation_avoids_huge_messages(self):
        huge = 10 ** 5000
        for value in (True, float("nan"), float("inf"), huge, -huge,
                      "1.0", 0.0, -1.0):
            with self.subTest(parameter="lx", value=type(value).__name__):
                with self.assertRaises(catory.ModelError) as caught:
                    rectangle_q4(value, 1.0, 1, 1)
                self.assertLess(len(str(caught.exception)), 500)
        for value in (True, float("nan"), float("inf"), huge, -huge,
                      "1.0", 0.0, -1.0):
            with self.subTest(parameter="ly", value=type(value).__name__):
                with self.assertRaises(catory.ModelError) as caught:
                    rectangle_q4(1.0, value, 1, 1)
                self.assertLess(len(str(caught.exception)), 500)
        for key in ("nx", "ny"):
            for value in (True, 0, -1, 1_000_001, 1.5, huge, -huge):
                with self.subTest(key=key, value=value):
                    args = [1.0, 1.0, 1, 1]
                    args[2 if key == "nx" else 3] = value
                    with self.assertRaises(catory.ModelError) as caught:
                        rectangle_q4(*args)
                    self.assertLess(len(str(caught.exception)), 500)


class PatchTestQ4(unittest.TestCase):
    def test_linear_patch_test_exact_on_distorted_trapezoids(self):
        mesh = _distorted_mesh()
        young = 210e9
        poisson = 0.3
        fixed = {}
        boundary = (0, 1, 2, 3, 5, 6, 7, 8)
        for node in boundary:
            x, y = mesh.points[node]
            fixed[(node, "x")] = 1e-3 * x + 0.4e-3 * y
            fixed[(node, "y")] = -0.2e-3 * x + 0.8e-3 * y
        result = solve_q4(
            mesh, young_Pa=young, poisson=poisson, fixed_dofs=fixed)
        self.assertEqual(result.n_free_dofs, 2)
        self.assertLess(result.relative_residual, 1e-12)
        self.assertLess(result.equilibrium_N, 1e-6)
        self.assertLess(result.moment_equilibrium_N_m, 1e-6)
        x, y = mesh.points[4]
        expected_ux = 1e-3 * x + 0.4e-3 * y
        expected_uy = -0.2e-3 * x + 0.8e-3 * y
        self.assertLess(abs(result.displacements[4][0] - expected_ux), 1e-12)
        self.assertLess(abs(result.displacements[4][1] - expected_uy), 1e-12)
        exx = 1e-3
        eyy = 0.8e-3
        gamma = (0.4e-3 - 0.2e-3)
        c = young / (1.0 - poisson * poisson)
        expected_sxx = c * (exx + poisson * eyy)
        expected_syy = c * (poisson * exx + eyy)
        expected_sxy = c * (1.0 - poisson) / 2.0 * gamma
        for sxx, syy, sxy, von_mises in result.element_stresses_Pa:
            self.assertLess(abs(sxx - expected_sxx),
                            1e-9 * abs(expected_sxx))
            self.assertLess(abs(syy - expected_syy),
                            1e-9 * abs(expected_syy))
            self.assertLess(abs(sxy - expected_sxy),
                            1e-9 * abs(expected_sxx))
            self.assertTrue(math.isfinite(von_mises))
            self.assertGreater(von_mises, 0.0)


class UniaxialTractionQ4(unittest.TestCase):
    young = 210e9
    poisson = 0.3
    stress = 1.0e6
    thickness = 2.0
    length = 1.0
    height = 1.0

    def _solve(self, plane_strain):
        mesh = rectangle_q4(self.length, self.height, 1, 2)
        fixed = {}
        for node, (x, y) in enumerate(mesh.points):
            if abs(x) <= 1e-12:
                fixed[(node, "x")] = 0.0
        fixed[(0, "y")] = 0.0
        total = self.stress * self.thickness * self.height
        right = sorted(
            (node for node, (x, y) in enumerate(mesh.points)
             if abs(x - self.length) <= 1e-12),
            key=lambda node: mesh.points[node][1])
        self.assertEqual(len(right), 3)
        weights = (0.25, 0.5, 0.25)
        forces = {(node, "x"): total * weight
                  for node, weight in zip(right, weights)}
        return mesh, solve_q4(
            mesh, young_Pa=self.young, poisson=self.poisson,
            thickness_m=self.thickness, plane_strain=plane_strain,
            fixed_dofs=fixed, nodal_forces=forces)

    def test_plane_stress_uniaxial_traction_and_poisson(self):
        mesh, result = self._solve(False)
        self.assertFalse(result.plane_strain)
        self.assertEqual(result.thickness_m, self.thickness)
        eps_x = self.stress / self.young
        eps_y = -self.poisson * eps_x
        expected_vm = self.stress
        for sxx, syy, sxy, von_mises in result.element_stresses_Pa:
            self.assertLess(abs(sxx - self.stress), 1e-8 * self.stress)
            self.assertLess(abs(syy), 1e-8 * self.stress)
            self.assertLess(abs(sxy), 1e-8 * self.stress)
            self.assertLess(abs(von_mises - expected_vm),
                            1e-8 * expected_vm)
        for node, (x, y) in enumerate(mesh.points):
            self.assertLess(
                abs(result.displacements[node][0] - eps_x * x),
                1e-12)
            self.assertLess(
                abs(result.displacements[node][1] - eps_y * y),
                1e-12)

    def test_plane_strain_uniaxial_traction_and_von_mises(self):
        mesh, result = self._solve(True)
        self.assertTrue(result.plane_strain)
        eps_x = self.stress * (1.0 - self.poisson ** 2) / self.young
        eps_y = -self.poisson / (1.0 - self.poisson) * eps_x
        szz = self.poisson * self.stress
        expected_vm = math.sqrt(0.5 * (
            (self.stress - 0.0) ** 2
            + (0.0 - szz) ** 2
            + (szz - self.stress) ** 2))
        for sxx, syy, sxy, von_mises in result.element_stresses_Pa:
            self.assertLess(abs(sxx - self.stress), 1e-8 * self.stress)
            self.assertLess(abs(syy), 1e-8 * self.stress)
            self.assertLess(abs(sxy), 1e-8 * self.stress)
            self.assertLess(abs(von_mises - expected_vm),
                            1e-8 * expected_vm)
        for node, (x, y) in enumerate(mesh.points):
            self.assertLess(
                abs(result.displacements[node][0] - eps_x * x),
                1e-12)
            self.assertLess(
                abs(result.displacements[node][1] - eps_y * y),
                1e-12)


class CantileverQ4(unittest.TestCase):
    length = 5.0
    height = 1.0
    young = 210e9
    poisson = 0.3
    load = 100.0

    def _timoshenko(self):
        inertia = self.height ** 3 / 12.0
        area = self.height
        shear_modulus = self.young / (2.0 * (1.0 + self.poisson))
        bending = self.load * self.length ** 3 / (
            3.0 * self.young * inertia)
        shear = self.load * self.length / (
            (5.0 / 6.0) * shear_modulus * area)
        return bending + shear

    def _solve_q4(self, nx, ny):
        mesh = rectangle_q4(self.length, self.height, nx, ny)
        left = [node for node, (x, _) in enumerate(mesh.points)
                if abs(x) <= 1e-12]
        fixed = {(node, "x"): 0.0 for node in left}
        pin = min(left, key=lambda node: abs(
            mesh.points[node][1] - self.height / 2.0))
        fixed[(pin, "y")] = 0.0
        right = sorted(
            (node for node, (x, _) in enumerate(mesh.points)
             if abs(x - self.length) <= 1e-12),
            key=lambda node: mesh.points[node][1])
        h = self.height / ny
        if ny == 1:
            weights = [0.5, 0.5]
        else:
            weights = [h / (2.0 * self.height)] + [
                h / self.height] * (ny - 1) + [
                h / (2.0 * self.height)]
        forces = {(node, "y"): -self.load * weight
                  for node, weight in zip(right, weights)}
        result = solve_q4(
            mesh, young_Pa=self.young, poisson=self.poisson,
            fixed_dofs=fixed, nodal_forces=forces)
        tip = min(right, key=lambda node: abs(
            mesh.points[node][1] - self.height / 2.0))
        return mesh, result, abs(result.displacements[tip][1])

    def test_monotone_convergence_to_timoshenko_and_better_than_t3(self):
        timoshenko = self._timoshenko()
        errors = []
        for nx, ny in ((4, 1), (8, 2), (16, 4)):
            _, result, deflection = self._solve_q4(nx, ny)
            self.assertLess(result.relative_residual, 1e-11)
            self.assertLess(result.equilibrium_N,
                            1e-8 * self.load)
            self.assertLess(result.moment_equilibrium_N_m,
                            1e-8 * self.load * self.length)
            error = abs(deflection / timoshenko - 1.0)
            errors.append(error)
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], errors[1])
        self.assertLess(errors[2], 0.05)

        mesh3 = catory.rectangle(self.length, self.height, 4, 1)
        left = [node for node, (x, _) in enumerate(mesh3.points)
                if abs(x) <= 1e-12]
        fixed3 = {(node, 0): 0.0 for node in left}
        pin = min(left, key=lambda node: mesh3.points[node][1])
        fixed3[(pin, 1)] = 0.0
        right = [node for node, (x, _) in enumerate(mesh3.points)
                 if abs(x - self.length) <= 1e-12]
        forces3 = {(node, 1): -self.load / len(right)
                   for node in right}
        solution3, map3 = _solve_t3_cst(
            mesh3, self.young, self.poisson, fixed3, forces3)
        deflection3 = abs(sum(
            solution3[map3[(node, 1)]] for node in right) / len(right))
        error3 = abs(deflection3 / timoshenko - 1.0)
        self.assertGreater(error3, errors[0] * 1.2)
        self.assertGreater(error3, 0.5)


class JsonAndVtuQ4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = rectangle_q4(1.0, 1.0, 2, 1)
        cls.result = solve_q4(
            cls.mesh, young_Pa=210e9, poisson=0.3,
            fixed_dofs=[(0, "x"), (0, "y"), (3, "x")],
            nodal_forces={(2, "y"): -10.0})

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()
        self.assertIsInstance(self.result, Q4Result)
        self.assertIsInstance(self.mesh, MeshQ4)

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(
            set(decoded),
            {"displacements", "reactions", "element_stresses_Pa",
             "relative_residual", "equilibrium_N",
             "moment_equilibrium_N_m", "plane_strain", "thickness_m",
             "n_nodes", "n_elements", "n_free_dofs"})
        self.assertEqual(len(decoded["displacements"]),
                         self.result.n_nodes)
        self.assertEqual(len(decoded["reactions"]),
                         self.result.n_nodes)
        self.assertEqual(len(decoded["element_stresses_Pa"]),
                         self.result.n_elements)
        self.assertTrue(all(len(row) == 2
                            for row in decoded["displacements"]))
        self.assertTrue(all(len(row) == 4
                            for row in decoded["element_stresses_Pa"]))
        self.assertEqual(decoded["plane_strain"], False)
        self.assertEqual(decoded["thickness_m"], 1.0)
        self.assertEqual(decoded["n_nodes"], self.result.n_nodes)
        self.assertEqual(decoded["n_elements"], self.result.n_elements)
        self.assertEqual(decoded["n_free_dofs"],
                         self.result.n_free_dofs)

    def test_write_vtu_type_9_and_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "q4.vtu"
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
                             ["9"] * self.result.n_elements)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(4 * (i + 1)) for i in range(self.result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(len(connectivity), 4 * self.result.n_elements)
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in self.mesh.cells for node in cell))
            points = piece.find("./Points/DataArray")
            self.assertEqual(len(points.text.split()),
                             3 * self.result.n_nodes)
            point_names = {
                node.attrib["Name"]
                for node in piece.findall("./PointData/DataArray")}
            self.assertEqual(point_names, {"displacement_m", "reaction_N"})
            cell_names = {
                node.attrib["Name"]
                for node in piece.findall("./CellData/DataArray")}
            self.assertEqual(cell_names, {"stress_Pa", "von_mises_Pa"})

    def test_write_vtu_refuses_symlinks_and_heavy_lock(self):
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

        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(self.mesh, Path("/tmp/catory-heavy.lock"))
        with self.assertRaises(catory.ModelError):
            self.result.write_vtu(
                catory.rectangle(1.0, 1.0, 2, 1),
                Path(tempfile.gettempdir()) / "unused_q4.vtu")


class RefusalsQ4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = rectangle_q4(1.0, 1.0, 2, 1)
        cls.fixed = [(0, "x"), (0, "y"), (3, "x"), (3, "y")]
        cls.base = {
            "young_Pa": 210e9,
            "poisson": 0.3,
            "thickness_m": 1.0,
            "plane_strain": False,
            "fixed_dofs": cls.fixed,
        }

    def test_huge_integers_raise_model_error_without_huge_message(self):
        huge = 10 ** 5000
        for key in ("young_Pa", "poisson", "thickness_m", "plane_strain"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_q4(self.mesh, **dict(self.base, **{key: huge}))
                self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="negative_huge_young"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_q4(self.mesh, **dict(self.base, young_Pa=-huge))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="fixed_displacement"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_q4(self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): huge}))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="nodal_force"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_q4(self.mesh, **dict(
                    self.base, nodal_forces={(2, "y"): huge}))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="node_index"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_q4(self.mesh, **dict(
                    self.base, fixed_dofs={(huge, "x"): 0.0}))
            self.assertLess(len(str(caught.exception)), 500)

    def test_material_and_geometry_guardrails(self):
        for key, value in (
                ("young_Pa", 0.0), ("young_Pa", -1.0),
                ("young_Pa", float("nan")), ("young_Pa", float("inf")),
                ("young_Pa", True), ("young_Pa", "210e9"),
                ("poisson", float("nan")), ("poisson", float("inf")),
                ("poisson", True), ("poisson", "0.3"),
                ("thickness_m", 0.0), ("thickness_m", -1.0),
                ("thickness_m", float("nan")), ("thickness_m", True),
                ("plane_strain", 1), ("plane_strain", "yes")):
            with self.subTest(key=key, value=value):
                with self.assertRaises(catory.ModelError):
                    solve_q4(self.mesh, **dict(self.base, **{key: value}))
        for plane_strain in (False, True):
            for bad_nu in (math.nextafter(0.5, 0.0),
                           math.nextafter(-1.0, 0.0), 0.5, -1.0):
                with self.subTest(plane_strain=plane_strain, nu=bad_nu):
                    with self.assertRaisesRegex(
                            catory.ModelError, "singular limits"):
                        solve_q4(
                            self.mesh, **dict(
                                self.base, poisson=bad_nu,
                                plane_strain=plane_strain))

    def test_mesh_and_quadrilateral_refusals(self):
        with self.assertRaises(catory.ModelError):
            solve_q4(catory.rectangle(1.0, 1.0, 2, 1),
                     young_Pa=1e6, poisson=0.3,
                     fixed_dofs=self.fixed)
        concave = MeshQ4(
            points=((0.0, 0.0), (2.0, 0.0), (0.5, 0.5), (2.0, 2.0)),
            cells=((0, 1, 2, 3),))
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_q4(concave, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=[(0, "x"), (0, "y"), (3, "x")])
        clockwise = MeshQ4(
            points=((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)),
            cells=((0, 1, 2, 3),))
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_q4(clockwise, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=[(0, "x"), (0, "y"), (2, "x")])
        collapsed = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
            cells=((0, 1, 2, 3),))
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_q4(collapsed, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=[(0, "x"), (0, "y"), (3, "x")])
        duplicate = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            cells=((0, 1, 2, 2),))
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            solve_q4(duplicate, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=self.fixed)

    def test_rigid_translation_and_rotation_refused_at_any_E(self):
        for young in (1.0, 1e-170):
            with self.subTest(mode="translation", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_q4(
                        self.mesh, young_Pa=young, poisson=0.3,
                        fixed_dofs=[(0, "x"), (0, "y")])
            rotation_only = {
                (node, "x"): 0.0 for node in (0, 1, 2)}
            rotation_only.update({
                (node, "y"): 0.0 for node in (0, 3)})
            with self.subTest(mode="rotation", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_q4(
                        self.mesh, young_Pa=young, poisson=0.3,
                        fixed_dofs=rotation_only)
            with self.subTest(mode="unconstrained", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_q4(self.mesh, young_Pa=young, poisson=0.3)

    def test_subnormal_load_and_overflow_refusals(self):
        with self.assertRaises(catory.SolveFailed):
            solve_q4(
                self.mesh, young_Pa=210e9, poisson=0.3,
                fixed_dofs=[(0, "x"), (0, "y"), (3, "x")],
                nodal_forces={(2, "y"): 1e-310})
        for kwargs in (
                {"young_Pa": 1.5e308, "poisson": 0.3},
                {"young_Pa": 210e9, "poisson": 0.3,
                 "thickness_m": 1e306,
                 "nodal_forces": {(2, "y"): 9e307}},
                {"young_Pa": 1e-170, "poisson": 0.3,
                 "nodal_forces": {(2, "y"): 1e140}}):
            with self.subTest(kwargs=tuple(kwargs)):
                with self.assertRaises(
                        (catory.ModelError, catory.SolveFailed)):
                    solve_q4(
                        self.mesh,
                        fixed_dofs=[(0, "x"), (0, "y"), (3, "x")],
                        **kwargs)

    def test_tiny_E_von_mises_does_not_underflow_or_overflow(self):
        tiny = solve_q4(
            self.mesh, young_Pa=1e-170, poisson=0.0,
            fixed_dofs=[(0, "x"), (0, "y"), (3, "x")],
            nodal_forces={(2, "y"): 1e-170})
        self.assertLess(tiny.relative_residual, 1e-10)
        self.assertGreater(tiny.element_stresses_Pa[0][3], 0.0)
        self.assertTrue(math.isfinite(tiny.element_stresses_Pa[0][3]))
        huge = solve_q4(
            self.mesh, young_Pa=1.0, poisson=0.0,
            fixed_dofs=[(0, "x"), (0, "y"), (3, "x")],
            nodal_forces={(2, "y"): 1e160})
        self.assertTrue(math.isfinite(huge.element_stresses_Pa[0][3]))
        self.assertGreater(huge.element_stresses_Pa[0][3], 1e155)

    def test_free_dof_limit_and_all_fixed_refusal(self):
        all_fixed = {
            (node, axis): 0.0
            for node in range(len(self.mesh.points))
            for axis in ("x", "y")
        }
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_q4(self.mesh, young_Pa=210e9, poisson=0.3,
                     fixed_dofs=all_fixed)
        big = rectangle_q4(1.0, 1.0, 16, 8)
        with self.assertRaisesRegex(catory.ModelError, "300"):
            solve_q4(big, young_Pa=210e9, poisson=0.3)

    def test_astra_regressions_translation_invariance_and_quadrature_underflow(self):
        # 1. Exact translation invariance at 2**52.
        # 2. Extreme small length L=1e-100, E=1e80, t=1e-123 without det*t underflow.
        cases = (
            ("reference", 0.0, 1.0, 1.0, 1.0, 0.5),
            ("translation_2p52", float(2**52), 1.0, 1.0, 1.0, 0.5),
            ("tiny_length_underflow", 0.0, 1e-100, 1e80, 1e-123, 5e-147),
        )
        for label, shift, L, E, t, F in cases:
            with self.subTest(case=label):
                base = rectangle_q4(L, L, 1, 1)
                mesh = MeshQ4(
                    tuple((x + shift, y) for x, y in base.points),
                    base.cells)
                res = solve_q4(
                    mesh, young_Pa=E, poisson=0.0, thickness_m=t,
                    fixed_dofs=[(0, "x"), (0, "y"), (2, "x")],
                    nodal_forces={(1, "x"): F, (3, "x"): F})
                expected_u = 2.0 * F / (E * t)
                expected_s = 2.0 * F / (L * t)
                self.assertTrue(
                    math.isclose(res.displacements[1][0], expected_u, rel_tol=1e-12),
                    f"{label}: u={res.displacements[1][0]} != {expected_u}")
                self.assertTrue(
                    math.isclose(res.element_stresses_Pa[0][0], expected_s, rel_tol=1e-12),
                    f"{label}: sxx={res.element_stresses_Pa[0][0]} != {expected_s}")
                self.assertLessEqual(res.relative_residual, 1e-10)


if __name__ == "__main__":
    unittest.main()
