"""Quadratic serendipity Q8 plane elasticity: patch, beam, VTU and refusals."""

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
from catory.q4 import MeshQ4, rectangle_q4  # noqa: E402
from catory.q8 import (MeshQ8, Q8Result, q4_to_q8,  # noqa: E402
                       solve_q8)


def _q8_square(length):
    return q4_to_q8(rectangle_q4(length, length, 1, 1))


def _solve_uniform_tension(length, young, poisson, thickness, total_force,
                           plane_strain=False, shift=0.0):
    """Solve uniform x traction on one Q8 square with consistent edge loads."""
    base = _q8_square(length)
    if shift:
        mesh = MeshQ8(
            points=tuple((x + shift, y) for x, y in base.points),
            cells=base.cells)
    else:
        mesh = base
    left = sorted(
        (node for node, (x, _) in enumerate(base.points) if x == 0.0),
        key=lambda node: base.points[node][1])
    right = sorted(
        (node for node, (x, _) in enumerate(base.points) if x == length),
        key=lambda node: base.points[node][1])
    fixed = {(node, "x"): 0.0 for node in left}
    fixed[(left[0], "y")] = 0.0
    weights = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
    forces = {(node, "x"): total_force * weight
              for node, weight in zip(right, weights)}
    result = solve_q8(
        mesh, young_Pa=young, poisson=poisson, thickness_m=thickness,
        plane_strain=plane_strain, fixed_dofs=fixed, nodal_forces=forces)
    return result, mesh, base


def _quadratic_coefficients(young, poisson, plane_strain):
    """General quadratic displacement satisfying equilibrium without body force."""
    if plane_strain:
        denominator = (1.0 + poisson) * (1.0 - 2.0 * poisson)
        c11 = young * (1.0 - poisson) / denominator
        c12 = young * poisson / denominator
        c33 = young * 0.5 * (1.0 - 2.0 * poisson) / denominator
    else:
        denominator = 1.0 - poisson * poisson
        c11 = young / denominator
        c12 = c11 * poisson
        c33 = c11 * 0.5 * (1.0 - poisson)
    a = 1.0e-4
    b = 2.0e-4
    c = -1.5e-4
    d = 2.0e-4
    e = -1.0e-4
    f = 1.0e-4
    g = -0.8e-4
    h = 1.3e-4
    i = -0.5e-4
    j = 1.5e-4
    k = -(2.0 * c11 * d + 2.0 * c33 * f) / (c12 + c33)
    l = -((c33 + c12) * e + 2.0 * c33 * j) / (2.0 * c11)
    return (a, b, c, d, e, f, g, h, i, j, k, l), (c11, c12, c33)


def _quadratic_displacement(point, coefficients):
    a, b, c, d, e, f, g, h, i, j, k, l = coefficients
    x, y = point
    return (
        a + b * x + c * y + d * x * x + e * x * y + f * y * y,
        g + h * x + i * y + j * x * x + k * x * y + l * y * y,
    )


def _quadratic_stresses(point, coefficients, elastic, poisson, plane_strain):
    a, b, c, d, e, f, g, h, i, j, k, l = coefficients
    c11, c12, c33 = elastic
    x, y = point
    exx = b + 2.0 * d * x + e * y
    eyy = i + k * x + 2.0 * l * y
    gamma = (c + h) + (e + 2.0 * j) * x + (2.0 * f + k) * y
    sxx = c11 * exx + c12 * eyy
    syy = c12 * exx + c11 * eyy
    sxy = c33 * gamma
    szz = poisson * (sxx + syy) if plane_strain else 0.0
    von_mises = math.sqrt(0.5 * (
        (sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * sxy * sxy)
    return sxx, syy, sxy, von_mises


class MeshQ8AndPromotionTests(unittest.TestCase):
    def test_promotion_shares_conforming_edge_midpoints(self):
        mesh4 = rectangle_q4(1.0, 1.0, 2, 1)
        points_before = tuple(mesh4.points)
        cells_before = tuple(mesh4.cells)
        mesh8 = q4_to_q8(mesh4)
        self.assertIsInstance(mesh8, MeshQ8)
        self.assertEqual(mesh4.points, points_before)
        self.assertEqual(mesh4.cells, cells_before)
        self.assertEqual(mesh8, q4_to_q8(mesh4))
        self.assertEqual(len(mesh8.points), 13)
        self.assertEqual(mesh8.cells, (
            (0, 1, 4, 3, 6, 7, 8, 9),
            (1, 2, 5, 4, 10, 11, 12, 7),
        ))
        # The shared edge (1, 4) uses the same midpoint node 7 in both cells.
        self.assertEqual(mesh8.cells[0][5], 7)
        self.assertEqual(mesh8.cells[1][7], 7)
        expected_midpoints = {
            6: (0.25, 0.0), 7: (0.5, 0.5), 8: (0.25, 1.0), 9: (0.0, 0.5),
            10: (0.75, 0.0), 11: (1.0, 0.5), 12: (0.75, 1.0),
        }
        for node, expected in expected_midpoints.items():
            self.assertEqual(mesh8.points[node], expected)

    def test_promotion_preserves_distorted_vertex_positions(self):
        mesh4 = MeshQ4(
            points=(
                (0.0, 0.0), (1.05, 0.03), (2.0, 0.0),
                (0.06, 0.48), (1.02, 0.55), (1.96, 0.5),
                (0.0, 1.0), (0.92, 0.97), (2.0, 1.0),
            ),
            cells=((0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)),
        )
        before_points = tuple(mesh4.points)
        before_cells = tuple(mesh4.cells)
        mesh8 = q4_to_q8(mesh4)
        self.assertEqual(mesh4.points, before_points)
        self.assertEqual(mesh4.cells, before_cells)
        self.assertEqual(mesh8.points[:len(mesh4.points)], mesh4.points)
        self.assertEqual(len(mesh8.points), 9 + 12)
        for cell4, cell8 in zip(mesh4.cells, mesh8.cells):
            self.assertEqual(cell8[:4], cell4)
            for edge, midpoint in enumerate(cell8[4:]):
                a = cell8[edge]
                b = cell8[(edge + 1) % 4]
                (x0, y0) = mesh8.points[a]
                (x1, y1) = mesh8.points[b]
                self.assertEqual(
                    mesh8.points[midpoint],
                    ((x0 + x1) / 2.0, (y0 + y1) / 2.0))

    def test_promotion_refuses_degenerate_concave_and_inverted_q4(self):
        concave = MeshQ4(
            points=((0.0, 0.0), (2.0, 0.0), (0.5, 0.5), (2.0, 2.0)),
            cells=((0, 1, 2, 3),))
        clockwise = MeshQ4(
            points=((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)),
            cells=((0, 1, 2, 3),))
        collapsed = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
            cells=((0, 1, 2, 3),))
        duplicate = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            cells=((0, 1, 2, 2),))
        for label, mesh in (
                ("concave", concave), ("clockwise", clockwise),
                ("collapsed", collapsed)):
            with self.subTest(label=label):
                with self.assertRaisesRegex(
                        catory.ModelError,
                        "Jacobian|degenerate|inverted|concave"):
                    q4_to_q8(mesh)
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            q4_to_q8(duplicate)
        with self.assertRaisesRegex(catory.ModelError, "MeshQ4"):
            q4_to_q8(catory.rectangle(1.0, 1.0, 2, 1))


class PatchTestQ8(unittest.TestCase):
    def test_quadratic_patch_test_exact_on_affine_sheared_mesh(self):
        young = 210e9
        poisson = 0.3
        for plane_strain in (False, True):
            with self.subTest(plane_strain=plane_strain):
                coefficients, elastic = _quadratic_coefficients(
                    young, poisson, plane_strain)
                rectangular = q4_to_q8(rectangle_q4(2.0, 2.0, 2, 2))

                def affine(point):
                    x, y = point
                    return (x + 0.25 * y + 0.3, 1.1 * y - 0.2 * x + 0.4)

                mesh = MeshQ8(
                    points=tuple(affine(p) for p in rectangular.points),
                    cells=rectangular.cells)
                points_before = tuple(mesh.points)
                cells_before = tuple(mesh.cells)
                fixed = {}
                for node, (x0, y0) in enumerate(rectangular.points):
                    if (abs(x0) < 1e-12 or abs(x0 - 2.0) < 1e-12
                            or abs(y0) < 1e-12 or abs(y0 - 2.0) < 1e-12):
                        ux, uy = _quadratic_displacement(
                            mesh.points[node], coefficients)
                        fixed[(node, "x")] = ux
                        fixed[(node, "y")] = uy
                result = solve_q8(
                    mesh, young_Pa=young, poisson=poisson,
                    plane_strain=plane_strain, fixed_dofs=fixed)
                self.assertEqual(mesh.points, points_before)
                self.assertEqual(mesh.cells, cells_before)
                self.assertEqual(result.n_free_dofs, 10)
                self.assertLess(result.relative_residual, 1e-12)
                self.assertLess(result.equilibrium_N, 1e-5)
                self.assertLess(result.moment_equilibrium_N_m, 1e-4)
                max_error = 0.0
                for node, point in enumerate(mesh.points):
                    expected = _quadratic_displacement(point, coefficients)
                    for axis in (0, 1):
                        max_error = max(
                            max_error,
                            abs(result.displacements[node][axis]
                                - expected[axis]))
                self.assertLess(max_error, 1e-12)
                for index, cell in enumerate(mesh.cells):
                    vertices = [mesh.points[node] for node in cell[:4]]
                    center = (
                        sum(point[0] for point in vertices) / 4.0,
                        sum(point[1] for point in vertices) / 4.0)
                    expected = _quadratic_stresses(
                        center, coefficients, elastic, poisson, plane_strain)
                    got = result.element_stresses_Pa[index]
                    scale = max(abs(expected[0]), abs(expected[1]), 1.0)
                    for axis, value in enumerate(expected):
                        self.assertLess(abs(got[axis] - value),
                                        1e-9 * scale)


class UniaxialTractionQ8(unittest.TestCase):
    young = 210e9
    poisson = 0.3
    stress = 1.0e6
    thickness = 2.0
    length = 1.0

    def _solve(self, plane_strain):
        total = self.stress * self.thickness * self.length
        return _solve_uniform_tension(
            self.length, self.young, self.poisson, self.thickness, total,
            plane_strain=plane_strain)

    def _assert_uniform(self, plane_strain):
        result, mesh, base = self._solve(plane_strain)
        self.assertEqual(result.plane_strain, plane_strain)
        self.assertEqual(result.thickness_m, self.thickness)
        self.assertLess(result.relative_residual, 1e-11)
        if plane_strain:
            eps_x = self.stress * (1.0 - self.poisson ** 2) / self.young
            eps_y = -self.poisson / (1.0 - self.poisson) * eps_x
            szz = self.poisson * self.stress
            expected_vm = math.sqrt(0.5 * (
                (self.stress - 0.0) ** 2
                + (0.0 - szz) ** 2
                + (szz - self.stress) ** 2))
        else:
            eps_x = self.stress / self.young
            eps_y = -self.poisson * eps_x
            expected_vm = self.stress
        sxx, syy, sxy, von_mises = result.element_stresses_Pa[0]
        self.assertLess(abs(sxx - self.stress), 1e-8 * self.stress)
        self.assertLess(abs(syy), 1e-8 * self.stress)
        self.assertLess(abs(sxy), 1e-8 * self.stress)
        self.assertLess(abs(von_mises - expected_vm), 1e-8 * expected_vm)
        for node, (x, y) in enumerate(base.points):
            self.assertLess(
                abs(result.displacements[node][0] - eps_x * x), 1e-12)
            self.assertLess(
                abs(result.displacements[node][1] - eps_y * y), 1e-12)

    def test_plane_stress_uniaxial_traction_and_poisson(self):
        self._assert_uniform(False)

    def test_plane_strain_uniaxial_traction_and_von_mises(self):
        self._assert_uniform(True)


class CantileverQ8(unittest.TestCase):
    length = 4.0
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

    def _euler_bernoulli(self):
        inertia = self.height ** 3 / 12.0
        return self.load * self.length ** 3 / (3.0 * self.young * inertia)

    def _solve_q8(self, nx, ny):
        mesh = q4_to_q8(rectangle_q4(
            self.length, self.height, nx, ny))
        left = sorted(
            (node for node, (x, _) in enumerate(mesh.points)
             if abs(x) <= 1e-12),
            key=lambda node: mesh.points[node][1])
        fixed = {(node, "x"): 0.0 for node in left}
        pin = min(left, key=lambda node: abs(
            mesh.points[node][1] - self.height / 2.0))
        fixed[(pin, "y")] = 0.0
        right = sorted(
            (node for node, (x, _) in enumerate(mesh.points)
             if abs(x - self.length) <= 1e-12),
            key=lambda node: mesh.points[node][1])
        weights = []
        for index in range(len(right)):
            if index % 2 == 1:
                weights.append(2.0 / (3.0 * ny))
            elif index == 0 or index == len(right) - 1:
                weights.append(1.0 / (6.0 * ny))
            else:
                weights.append(1.0 / (3.0 * ny))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        forces = {(node, "y"): -self.load * weight
                  for node, weight in zip(right, weights)}
        result = solve_q8(
            mesh, young_Pa=self.young, poisson=self.poisson,
            fixed_dofs=fixed, nodal_forces=forces)
        tip = min(right, key=lambda node: abs(
            mesh.points[node][1] - self.height / 2.0))
        return result, abs(result.displacements[tip][1])

    def test_cantilever_4x1_nearly_exact_and_no_shear_locking(self):
        timoshenko = self._timoshenko()
        euler_bernoulli = self._euler_bernoulli()
        errors = {}
        deflections = {}
        for nx, ny in ((2, 1), (4, 1), (8, 1)):
            result, deflection = self._solve_q8(nx, ny)
            self.assertLess(result.relative_residual, 1e-11)
            self.assertLess(result.equilibrium_N,
                            1e-8 * self.load)
            self.assertLess(result.moment_equilibrium_N_m,
                            1e-8 * self.load * self.length)
            errors[(nx, ny)] = abs(deflection / timoshenko - 1.0)
            deflections[(nx, ny)] = deflection
        # Mesh refinement is monotone towards the Timoshenko reference.
        self.assertLess(errors[(4, 1)], errors[(2, 1)])
        self.assertLess(errors[(8, 1)], errors[(4, 1)])
        # The 4x1 Q8 beam is within 1% of Timoshenko.
        self.assertLess(errors[(4, 1)], 0.01)
        # No shear locking: the deflection clearly exceeds Euler-Bernoulli
        # and stays above 98% of the Timoshenko value.
        self.assertGreater(deflections[(4, 1)], euler_bernoulli)
        self.assertGreater(deflections[(4, 1)], 0.98 * timoshenko)


class JsonAndVtuQ8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = q4_to_q8(rectangle_q4(1.0, 1.0, 2, 1))
        left = sorted(
            (node for node, (x, _) in enumerate(cls.mesh.points)
             if abs(x) <= 1e-12),
            key=lambda node: cls.mesh.points[node][1])
        fixed = {(node, "x"): 0.0 for node in left}
        fixed[(left[0], "y")] = 0.0
        cls.result = solve_q8(
            cls.mesh, young_Pa=210e9, poisson=0.3,
            fixed_dofs=fixed, nodal_forces={(2, "y"): -10.0})

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()
        self.assertIsInstance(self.result, Q8Result)
        self.assertIsInstance(self.mesh, MeshQ8)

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

    def test_write_vtu_type_23_and_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "q8.vtu"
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
                             ["23"] * self.result.n_elements)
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
            self.assertEqual(len(points.text.split()),
                             3 * self.result.n_nodes)
            point_names = {
                node.attrib["Name"]
                for node in piece.findall("./PointData/DataArray")}
            self.assertEqual(point_names,
                             {"displacement_m", "reaction_N"})
            cell_names = {
                node.attrib["Name"]
                for node in piece.findall("./CellData/DataArray")}
            self.assertEqual(cell_names,
                             {"stress_Pa", "von_mises_Pa"})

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
                q4_to_q8(rectangle_q4(1.0, 1.0, 1, 1)),
                Path(tempfile.gettempdir()) / "unused_q8.vtu")


class RefusalsQ8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = _q8_square(1.0)
        cls.fixed = [
            (0, "x"), (0, "y"), (2, "x"), (7, "x"),
        ]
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
                    solve_q8(self.mesh, **dict(self.base, **{key: huge}))
                self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="negative_huge_young"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_q8(self.mesh, **dict(self.base, young_Pa=-huge))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="fixed_displacement"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_q8(self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): huge}))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="nodal_force"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_q8(self.mesh, **dict(
                    self.base, nodal_forces={(1, "x"): huge}))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="node_index"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_q8(self.mesh, **dict(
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
                    solve_q8(self.mesh, **dict(self.base, **{key: value}))
        for plane_strain in (False, True):
            for bad_nu in (math.nextafter(0.5, 0.0),
                           math.nextafter(-1.0, 0.0), 0.5, -1.0):
                with self.subTest(plane_strain=plane_strain, nu=bad_nu):
                    with self.assertRaisesRegex(
                            catory.ModelError, "singular limits"):
                        solve_q8(
                            self.mesh, **dict(
                                self.base, poisson=bad_nu,
                                plane_strain=plane_strain))
        with self.assertRaises(catory.ModelError):
            solve_q8(catory.rectangle(1.0, 1.0, 2, 1),
                     young_Pa=1e6, poisson=0.3,
                     fixed_dofs=self.fixed)
        duplicate = MeshQ8(
            points=self.mesh.points,
            cells=((0, 1, 3, 2, 4, 5, 6, 6),))
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            solve_q8(duplicate, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=self.fixed)

    def test_moved_midpoint_negative_jacobian_at_vertex_refused(self):
        points = list(self.mesh.points)
        # Moving the bottom midpoint to (3, 0.5) inverts the Jacobian at the
        # bottom-right vertex (1, 0).
        points[4] = (3.0, 0.5)
        moved = MeshQ8(points=tuple(points), cells=self.mesh.cells)
        with self.assertRaisesRegex(
                catory.ModelError,
                "Jacobian|degenerate|inverted|concave"):
            solve_q8(moved, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=self.fixed)
        locally_inverted = MeshQ8(
            points=((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),
                    (2.0, 2.0), (7.0, 2.0), (2.0, 4.0), (0.0, 2.0)),
            cells=(tuple(range(8)),))
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|inverted|degenerate"):
            solve_q8(
                locally_inverted, young_Pa=1000.0, poisson=0.3,
                fixed_dofs=[(i, a) for i in (0, 3, 7) for a in ("x", "y")],
                nodal_forces={(5, "x"): -1.0})

    def test_rigid_translation_and_rotation_refused_at_any_E(self):
        for young in (1.0, 1e-170):
            with self.subTest(mode="translation", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_q8(
                        self.mesh, young_Pa=young, poisson=0.3,
                        fixed_dofs=[(0, "x"), (0, "y")])
            rotation_only = {
                (node, "x"): 0.0 for node in (0, 1, 4)}
            rotation_only.update({
                (node, "y"): 0.0 for node in (0, 2, 7)})
            with self.subTest(mode="rotation", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_q8(
                        self.mesh, young_Pa=young, poisson=0.3,
                        fixed_dofs=rotation_only)
            with self.subTest(mode="unconstrained", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_q8(self.mesh, young_Pa=young, poisson=0.3)

    def test_subnormal_load_and_overflow_refusals(self):
        with self.assertRaises(catory.SolveFailed):
            solve_q8(
                self.mesh, young_Pa=210e9, poisson=0.3,
                fixed_dofs=self.fixed,
                nodal_forces={(1, "x"): 1e-310})
        for kwargs in (
                {"young_Pa": 1.5e308, "poisson": 0.3},
                {"young_Pa": 210e9, "poisson": 0.3,
                 "thickness_m": 1e306,
                 "nodal_forces": {(1, "x"): 9e307}},
                {"young_Pa": 1e-170, "poisson": 0.3,
                 "nodal_forces": {(1, "x"): 1e140}}):
            with self.subTest(kwargs=tuple(kwargs)):
                with self.assertRaises(
                        (catory.ModelError, catory.SolveFailed)):
                    solve_q8(
                        self.mesh, fixed_dofs=self.fixed, **kwargs)

    def test_tiny_E_von_mises_does_not_underflow_or_overflow(self):
        tiny = solve_q8(
            self.mesh, young_Pa=1e-170, poisson=0.0,
            fixed_dofs=self.fixed,
            nodal_forces={(1, "x"): 1e-170})
        self.assertLess(tiny.relative_residual, 1e-10)
        self.assertGreater(tiny.element_stresses_Pa[0][3], 0.0)
        self.assertTrue(math.isfinite(tiny.element_stresses_Pa[0][3]))
        huge = solve_q8(
            self.mesh, young_Pa=1.0, poisson=0.0,
            fixed_dofs=self.fixed,
            nodal_forces={(1, "x"): 1e160})
        self.assertTrue(math.isfinite(huge.element_stresses_Pa[0][3]))
        self.assertGreater(huge.element_stresses_Pa[0][3], 1e155)

    def test_free_dof_limit_and_all_fixed_refusal(self):
        all_fixed = {
            (node, axis): 0.0
            for node in range(len(self.mesh.points))
            for axis in ("x", "y")
        }
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_q8(self.mesh, young_Pa=210e9, poisson=0.3,
                     fixed_dofs=all_fixed)
        big = q4_to_q8(rectangle_q4(1.0, 1.0, 12, 6))
        with self.assertRaisesRegex(catory.ModelError, "300"):
            solve_q8(big, young_Pa=210e9, poisson=0.3)

    def test_astra_regressions_translation_and_quadrature_underflow(self):
        # 1. Exact translation invariance at 2**52 with L=2 so all edge
        #    midpoint coordinates remain exactly representable.
        reference, _, base = _solve_uniform_tension(
            2.0, 1.0, 0.0, 1.0, 1.0)
        shifted, _, _ = _solve_uniform_tension(
            2.0, 1.0, 0.0, 1.0, 1.0, shift=float(2 ** 52))
        self.assertEqual(reference.displacements, shifted.displacements)
        self.assertEqual(
            reference.element_stresses_Pa,
            shifted.element_stresses_Pa)
        self.assertLessEqual(shifted.relative_residual, 1e-10)
        expected_u = 1.0
        expected_s = 1.0 / (2.0 * 1.0)
        for node, (x, _) in enumerate(base.points):
            if x == 2.0:
                self.assertTrue(math.isclose(
                    shifted.displacements[node][0], expected_u,
                    rel_tol=1e-12))
            self.assertTrue(math.isclose(
                shifted.element_stresses_Pa[0][0], expected_s,
                rel_tol=1e-12))

        # 2. Extreme small length with huge modulus and tiny thickness:
        #    no det(J) * thickness underflow in the quadrature.
        length = 1e-100
        young = 1e80
        thickness = 1e-123
        total_force = 1e-146
        extreme, _, extreme_base = _solve_uniform_tension(
            length, young, 0.0, thickness, total_force)
        expected_u = total_force / (young * thickness)
        expected_s = total_force / (length * thickness)
        self.assertLessEqual(extreme.relative_residual, 1e-10)
        self.assertTrue(math.isfinite(expected_s))
        for node, (x, _) in enumerate(extreme_base.points):
            if x == length:
                self.assertTrue(math.isclose(
                    extreme.displacements[node][0], expected_u,
                    rel_tol=1e-12),
                    f"u={extreme.displacements[node][0]} != {expected_u}")
        self.assertTrue(math.isclose(
            extreme.element_stresses_Pa[0][0], expected_s, rel_tol=1e-12),
            f"sxx={extreme.element_stresses_Pa[0][0]} != {expected_s}")
        self.assertTrue(all(
            math.isfinite(value)
            for row in extreme.displacements for value in row))

        # 3. Recentered moment equilibrium stays exact at 2**52 (even at 1e295).
        self.assertLess(shifted.moment_equilibrium_N_m, 1e-12)
        big_ref, _, _ = _solve_uniform_tension(2.0, 1e295, 0.0, 1.0, 1e293, shift=0.0)
        big_shifted, _, _ = _solve_uniform_tension(
            2.0, 1e295, 0.0, 1.0, 1e293, shift=float(2 ** 52))
        self.assertEqual(big_ref.displacements, big_shifted.displacements)

        # 4. Subnormal stiffness precision loss (E*t = 1e-322) must raise SolveFailed.
        with self.assertRaises(catory.SolveFailed):
            _solve_uniform_tension(1e20, 1e-200, 0.0, 1e-122, 6e-307)


if __name__ == "__main__":
    unittest.main()
