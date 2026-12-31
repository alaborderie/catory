"""Thermal Q4 conduction: patch tests, transient decay, JSON/VTU and refusals."""

import dataclasses
import json
import math
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.q4 import MeshQ4, rectangle_q4  # noqa: E402
from catory.thermal_q4 import (DENSE_DOF_LIMIT, VTK_QUAD,  # noqa: E402
                               ThermalQ4Result, ThermalQ4TransientResult,
                               ThermalQ4TransientStep, solve_thermal_q4,
                               solve_thermal_transient_q4)


def distorted_mesh():
    points = []
    for j in range(3):
        for i in range(3):
            x = float(i)
            y = float(j)
            if i == 1 and j == 1:
                x += 0.07
                y -= 0.04
            points.append((x, y))
    cells = []
    for j in range(2):
        for i in range(2):
            cells.append((
                j * 3 + i,
                j * 3 + i + 1,
                (j + 1) * 3 + i + 1,
                (j + 1) * 3 + i,
            ))
    return MeshQ4(points=tuple(points), cells=tuple(cells))


class ThermalPatchTests(unittest.TestCase):
    def test_linear_patch_on_distorted_q4_is_exact(self):
        mesh = distorted_mesh()
        a, b, c = 300.0, 2.0, -1.5
        conductivity = 3.7
        thickness = 0.25

        def exact(x, y):
            return a + b * x + c * y

        fixed = {
            node: exact(*point)
            for node, point in enumerate(mesh.points)
            if node not in (4,)
        }
        before_points = tuple(mesh.points)
        before_cells = tuple(mesh.cells)
        result = solve_thermal_q4(
            mesh, conductivity_W_mK=conductivity, thickness_m=thickness,
            fixed_temperatures=fixed)
        self.assertIsInstance(result, ThermalQ4Result)
        self.assertEqual(result.n_nodes, 9)
        self.assertEqual(result.n_elements, 4)
        self.assertEqual(result.n_free_dofs, 1)
        self.assertEqual(tuple(mesh.points), before_points)
        self.assertEqual(tuple(mesh.cells), before_cells)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLessEqual(abs(result.energy_balance_W), 1e-12)

        for node, point in enumerate(mesh.points):
            self.assertTrue(math.isclose(
                result.temperatures_K[node], exact(*point),
                rel_tol=0.0, abs_tol=1e-12))
        self.assertEqual(result.temperatures_K[4], exact(*mesh.points[4]))
        expected_flux = (-conductivity * b, -conductivity * c)
        for qx, qy in result.element_fluxes_W_m2:
            self.assertTrue(math.isclose(
                qx, expected_flux[0], rel_tol=0.0, abs_tol=1e-12))
            self.assertTrue(math.isclose(
                qy, expected_flux[1], rel_tol=0.0, abs_tol=1e-12))

    def test_plane_wall_with_uniform_source_is_exact(self):
        length = 2.0
        height = 1.0
        conductivity = 2.5
        thickness = 0.4
        source = 120.0
        mesh = rectangle_q4(length, height, 8, 1)
        fixed = {
            node: 0.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12 or abs(x - length) < 1e-12
        }
        result = solve_thermal_q4(
            mesh, conductivity_W_mK=conductivity, thickness_m=thickness,
            fixed_temperatures=fixed, heat_source_W_m3=source)
        self.assertEqual(result.n_free_dofs, 18 - 4)
        self.assertLessEqual(result.relative_residual, 1e-10)
        for node, (x, _y) in enumerate(mesh.points):
            expected = source * x * (length - x) / (2.0 * conductivity)
            self.assertTrue(math.isclose(
                result.temperatures_K[node], expected,
                rel_tol=0.0, abs_tol=1e-12), (node, expected))
        total_source = source * length * height * thickness
        self.assertTrue(math.isclose(
            sum(result.reactions_W), -total_source,
            rel_tol=0.0, abs_tol=1e-12 * total_source))
        self.assertLessEqual(abs(result.energy_balance_W), 1e-12 * total_source)
        # The centroid flux is -k q(L - 2x_c)/(2k) = -q(L - 2x_c)/2.
        for element, (cell, _ke) in enumerate(zip(
                mesh.cells, result.element_fluxes_W_m2)):
            x_coords = [mesh.points[node][0] for node in cell]
            centroid_x = sum(x_coords) / 4.0
            _qx, qy = result.element_fluxes_W_m2[element]
            self.assertAlmostEqual(qy, 0.0, places=12)
            self.assertTrue(math.isclose(
                _qx, -source * (length - 2.0 * centroid_x) / 2.0,
                rel_tol=0.0, abs_tol=1e-12))

    def test_per_element_source_and_nodal_flux_energy_balance(self):
        mesh = rectangle_q4(1.0, 1.0, 2, 1)
        fixed = {
            node: 0.0 for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12
        }
        sources = {0: 10.0, 1: -3.0}
        fluxes = {2: 1.25, 5: -0.5}
        result = solve_thermal_q4(
            mesh, conductivity_W_mK=0.75, thickness_m=0.2,
            fixed_temperatures=fixed, heat_source_W_m3=sources,
            nodal_fluxes_W=fluxes)
        self.assertEqual(len(result.element_fluxes_W_m2), 2)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLessEqual(abs(result.energy_balance_W), 1e-12)
        source_total = (10.0 - 3.0) * 1.0 * 0.5 * 0.2
        flux_total = 1.25 - 0.5
        self.assertTrue(math.isclose(
            sum(result.reactions_W), -(source_total + flux_total),
            rel_tol=0.0, abs_tol=1e-12))
        # Free nodes carry a near-zero reaction; only supports react.
        fixed_nodes = set(fixed)
        for node, reaction in enumerate(result.reactions_W):
            if node not in fixed_nodes:
                self.assertLessEqual(abs(reaction), 1e-12)

    def test_translation_by_2_pow_52_invariance(self):
        mesh = rectangle_q4(2.0, 1.0, 2, 1)
        fixed = {0: 10.0, 2: 20.0, 3: 10.0, 5: 20.0}
        base = solve_thermal_q4(
            mesh, conductivity_W_mK=5.0, fixed_temperatures=fixed,
            heat_source_W_m3=3.0, nodal_fluxes_W={4: 1.5})
        shift = float(2 ** 52)
        shifted = MeshQ4(
            points=tuple((x + shift, y - shift) for x, y in mesh.points),
            cells=mesh.cells)
        other = solve_thermal_q4(
            shifted, conductivity_W_mK=5.0, fixed_temperatures=fixed,
            heat_source_W_m3=3.0, nodal_fluxes_W={4: 1.5})
        self.assertEqual(base.n_free_dofs, other.n_free_dofs)
        for a, b in zip(base.temperatures_K, other.temperatures_K):
            self.assertLessEqual(abs(a - b), 1e-9)
        for row_a, row_b in zip(
                base.element_fluxes_W_m2, other.element_fluxes_W_m2):
            for a, b in zip(row_a, row_b):
                self.assertLessEqual(abs(a - b), 1e-9)
        for a, b in zip(base.reactions_W, other.reactions_W):
            self.assertLessEqual(abs(a - b), 1e-7)
        self.assertLessEqual(other.relative_residual, 1e-10)
        self.assertLessEqual(abs(other.energy_balance_W), 1e-12)


class TransientThermalTests(unittest.TestCase):
    def plate_setup(self, nx=8, length=1.0, height=1.0):
        mesh = rectangle_q4(length, height, nx, 1)
        fixed = {
            node: 0.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12 or abs(x - length) < 1e-12
        }
        initial = {
            node: math.sin(math.pi * x / length)
            for node, (x, _y) in enumerate(mesh.points)
        }
        midpoint = min(
            range(len(mesh.points)),
            key=lambda node: abs(mesh.points[node][0] - 0.5 * length))
        return mesh, fixed, initial, midpoint

    def test_1d_plate_mode_decay_and_temporal_convergence(self):
        mesh, fixed, initial, midpoint = self.plate_setup()
        conductivity = 1.0
        density = 1.0
        specific_heat = 1.0
        alpha = conductivity / (density * specific_heat)
        total_time = 0.05

        def run(scheme, n_steps, formulation="consistent"):
            result = solve_thermal_transient_q4(
                mesh, conductivity_W_mK=conductivity,
                density_kg_m3=density, specific_heat_J_kgK=specific_heat,
                fixed_temperatures=fixed,
                initial_temperatures=initial,
                dt_s=total_time / n_steps, n_steps=n_steps,
                scheme=scheme, capacity_formulation=formulation)
            self.assertIsInstance(result, ThermalQ4TransientResult)
            self.assertEqual(len(result.steps), n_steps + 1)
            self.assertEqual(result.steps[0].step, 0)
            self.assertEqual(result.steps[0].time_s, 0.0)
            self.assertEqual(result.steps[-1].step, n_steps)
            self.assertAlmostEqual(
                result.steps[-1].time_s, total_time, places=14)
            for expected, step in enumerate(result.steps):
                self.assertIsInstance(step, ThermalQ4TransientStep)
                self.assertEqual(step.step, expected)
                self.assertEqual(len(step.temperatures_K),
                                 len(mesh.points))
                self.assertAlmostEqual(
                    step.min_temperature_K,
                    min(step.temperatures_K), places=15)
                self.assertAlmostEqual(
                    step.max_temperature_K,
                    max(step.temperatures_K), places=15)
                self.assertLessEqual(step.relative_residual, 1e-10)
                self.assertEqual(len(result.to_dict()["steps"]),
                                 n_steps + 1)
            return result.steps[-1].temperatures_K[midpoint]

        exact = math.exp(-alpha * (math.pi / 1.0) ** 2 * total_time)
        for scheme in ("backward_euler", "crank_nicolson"):
            with self.subTest(scheme=scheme):
                value = run(scheme, 20)
                self.assertLessEqual(abs(value - exact), 0.01)
                for formulation in ("consistent", "lumped"):
                    with self.subTest(
                            formulation=formulation, scheme=scheme):
                        alternate = run(scheme, 20, formulation)
                        self.assertLessEqual(
                            abs(alternate - exact), 0.02)

        reference_cn = run("crank_nicolson", 320)
        reference_be = run("backward_euler", 400)
        cn_errors = [
            abs(run("crank_nicolson", n_steps) - reference_cn)
            for n_steps in (5, 10, 20)]
        be_errors = [
            abs(run("backward_euler", n_steps) - reference_be)
            for n_steps in (5, 10, 20)]
        self.assertLess(cn_errors[1], 0.3 * cn_errors[0])
        self.assertLess(cn_errors[2], 0.3 * cn_errors[1])
        self.assertLess(be_errors[1], 0.6 * be_errors[0])
        self.assertLess(be_errors[2], 0.6 * be_errors[1])

    def test_insulated_uniform_field_remains_constant(self):
        mesh = rectangle_q4(1.0, 1.0, 2, 1)
        for formulation in ("consistent", "lumped"):
            for scheme in ("backward_euler", "crank_nicolson"):
                with self.subTest(
                        formulation=formulation, scheme=scheme):
                    result = solve_thermal_transient_q4(
                        mesh, conductivity_W_mK=2.0,
                        density_kg_m3=5.0, specific_heat_J_kgK=3.0,
                        initial_temperatures=300.0,
                        dt_s=0.1, n_steps=4, scheme=scheme,
                        capacity_formulation=formulation)
                    self.assertEqual(result.n_free_dofs, 6)
                    self.assertEqual(len(result.steps), 5)
                    for step in result.steps:
                        for value in step.temperatures_K:
                            self.assertTrue(math.isclose(
                                value, 300.0, rel_tol=0.0, abs_tol=1e-10))
                        self.assertLessEqual(step.relative_residual, 1e-10)

    def test_nonzero_dirichlet_constant_field_stays_constant(self):
        mesh = rectangle_q4(1.0, 1.0, 2, 1)
        fixed = {0: 300.0, 3: 300.0}
        for formulation in ("consistent", "lumped"):
            for scheme in ("backward_euler", "crank_nicolson"):
                with self.subTest(
                        formulation=formulation, scheme=scheme):
                    result = solve_thermal_transient_q4(
                        mesh, conductivity_W_mK=2.0,
                        density_kg_m3=5.0, specific_heat_J_kgK=3.0,
                        fixed_temperatures=fixed,
                        initial_temperatures=300.0,
                        dt_s=0.05, n_steps=4, scheme=scheme,
                        capacity_formulation=formulation)
                    for step in result.steps:
                        for value in step.temperatures_K:
                            self.assertTrue(math.isclose(
                                value, 300.0, rel_tol=0.0, abs_tol=1e-9))
                        self.assertLessEqual(step.relative_residual, 1e-10)

    def test_transient_with_heat_source_and_fixed_temperature(self):
        mesh = rectangle_q4(1.0, 1.0, 2, 1)
        fixed = {0: 10.0, 1: 10.0, 3: 10.0}
        result = solve_thermal_transient_q4(
            mesh, conductivity_W_mK=1.0, density_kg_m3=2.0,
            specific_heat_J_kgK=3.0, fixed_temperatures=fixed,
            initial_temperatures=10.0, heat_source_W_m3=4.0,
            nodal_fluxes_W={5: 0.5}, dt_s=0.01, n_steps=5,
            scheme="crank_nicolson")
        self.assertEqual(result.steps[0].temperatures_K[0], 10.0)
        self.assertGreater(result.steps[-1].max_temperature_K, 10.0)
        for step in result.steps:
            self.assertLessEqual(step.relative_residual, 1e-10)
            self.assertEqual(step.temperatures_K[0], 10.0)
            self.assertEqual(len(step.temperatures_K), 6)


class JsonAndVtuThermalQ4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = rectangle_q4(1.0, 1.0, 2, 1)
        cls.result = solve_thermal_q4(
            cls.mesh, conductivity_W_mK=2.0, thickness_m=0.5,
            fixed_temperatures={0: 10.0, 3: 20.0},
            heat_source_W_m3=3.0, nodal_fluxes_W={4: 0.25})
        cls.transient = solve_thermal_transient_q4(
            cls.mesh, conductivity_W_mK=2.0, density_kg_m3=4.0,
            specific_heat_J_kgK=3.0, thickness_m=0.5,
            fixed_temperatures={0: 10.0, 3: 20.0},
            initial_temperatures=15.0, dt_s=0.02, n_steps=3,
            scheme="crank_nicolson", capacity_formulation="lumped")

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.transient.n_free_dofs = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.transient.steps[0].time_s = 1.0
        self.assertIsInstance(self.result, ThermalQ4Result)
        self.assertIsInstance(
            self.transient.steps[0], ThermalQ4TransientStep)

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(set(decoded), {
            "temperatures_K", "reactions_W", "element_fluxes_W_m2",
            "relative_residual", "energy_balance_W", "thickness_m",
            "n_nodes", "n_elements", "n_free_dofs",
        })
        self.assertEqual(len(decoded["temperatures_K"]),
                         self.result.n_nodes)
        self.assertEqual(len(decoded["reactions_W"]), self.result.n_nodes)
        self.assertEqual(len(decoded["element_fluxes_W_m2"]),
                         self.result.n_elements)
        self.assertTrue(all(
            len(row) == 2 for row in decoded["element_fluxes_W_m2"]))
        self.assertEqual(decoded["n_nodes"], self.result.n_nodes)
        self.assertEqual(decoded["n_elements"], self.result.n_elements)
        self.assertEqual(decoded["n_free_dofs"],
                         self.result.n_free_dofs)

        transient_payload = self.transient.to_dict()
        transient_text = json.dumps(transient_payload, allow_nan=False)
        transient_decoded = json.loads(transient_text)
        self.assertEqual(set(transient_decoded), {
            "steps", "dt_s", "scheme", "capacity_formulation",
            "n_nodes", "n_elements", "n_free_dofs",
        })
        self.assertEqual(len(transient_decoded["steps"]), 4)
        self.assertEqual(set(transient_decoded["steps"][0]), {
            "step", "time_s", "temperatures_K",
            "min_temperature_K", "max_temperature_K",
            "relative_residual",
        })
        self.assertEqual(transient_decoded["scheme"], "crank_nicolson")
        self.assertEqual(
            transient_decoded["capacity_formulation"], "lumped")

    def test_to_dict_rejects_non_finite_and_huge_values(self):
        for field, value in (
                ("temperatures_K", (math.nan, 0.0, 0.0, 0.0, 0.0, 0.0)),
                ("temperatures_K", (math.inf, 0.0, 0.0, 0.0, 0.0, 0.0)),
                ("reactions_W", (0.0, 0.0, 0.0, 0.0, math.nan, 0.0)),
                ("element_fluxes_W_m2", ((math.nan, 0.0), (0.0, 0.0))),
                ("relative_residual", math.nan),
                ("energy_balance_W", math.inf),
                ("thickness_m", math.nan),
                ("n_nodes", 10 ** 5000),
                ("n_elements", 10 ** 5000),
                ("n_free_dofs", 10 ** 5000)):
            with self.subTest(field=field):
                bad = dataclasses.replace(self.result, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

        step = self.transient.steps[0]
        for field, value in (
                ("step", 10 ** 5000),
                ("time_s", math.nan),
                ("temperatures_K",
                 (math.nan,) * len(step.temperatures_K)),
                ("min_temperature_K", math.inf),
                ("max_temperature_K", -math.inf),
                ("relative_residual", math.nan)):
            with self.subTest(step_field=field):
                bad_step = dataclasses.replace(step, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad_step.to_dict()
                self.assertLess(len(str(caught.exception)), 500)
        for field, value in (
                ("dt_s", math.nan),
                ("dt_s", -1.0),
                ("scheme", "theta"),
                ("capacity_formulation", "rowsum"),
                ("n_nodes", 10 ** 5000),
                ("steps", ())):
            with self.subTest(result_field=field):
                bad = dataclasses.replace(
                    self.transient, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

    def test_write_vtu_type_9_and_fields(self):
        before = (tuple(self.mesh.points), tuple(self.mesh.cells))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "thermal_q4.vtu"
            self.result.write_vtu(self.mesh, path)
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            self.assertEqual(root.attrib["type"], "UnstructuredGrid")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertEqual(piece.attrib["NumberOfPoints"],
                             str(self.result.n_nodes))
            self.assertEqual(piece.attrib["NumberOfCells"],
                             str(self.result.n_elements))
            arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(arrays["types"].text.split(),
                             [str(VTK_QUAD)] * self.result.n_elements)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(4 * (i + 1)) for i in range(self.result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in self.mesh.cells for node in cell))
            points = piece.find("./Points/DataArray")
            self.assertEqual(len(points.text.split()),
                             3 * self.result.n_nodes)
            point_names = {
                node.attrib["Name"]
                for node in piece.findall("./PointData/DataArray")}
            self.assertEqual(point_names, {"temperature_K", "reaction_W"})
            cell_names = {
                node.attrib["Name"]
                for node in piece.findall("./CellData/DataArray")}
            self.assertEqual(cell_names, {"heat_flux_W_m2"})
            flux_array = piece.find(
                "./CellData/DataArray[@Name='heat_flux_W_m2']")
            self.assertEqual(flux_array.attrib["NumberOfComponents"], "2")
        self.assertEqual(
            (tuple(self.mesh.points), tuple(self.mesh.cells)), before)

    def test_write_vtu_refuses_symlinks_and_heavy_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real_file = root / "keep.txt"
            real_file.write_text("do not touch", encoding="utf-8")
            link = root / "out.vtu"
            link.symlink_to(real_file)
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, link)
            self.assertEqual(real_file.read_text(encoding="utf-8"),
                             "do not touch")

            real_dir = root / "real"
            real_dir.mkdir()
            linked_dir = root / "linked"
            linked_dir.symlink_to(real_dir)
            parent_path = linked_dir / "out.vtu"
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, parent_path)
            self.assertFalse((real_dir / "out.vtu").exists())

        with self.assertRaisesRegex(ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock"))
        with self.assertRaises(ModelError):
            self.result.write_vtu(
                catory.rectangle(1.0, 1.0, 2, 1),
                Path(tempfile.gettempdir()) / "unused_thermal_q4.vtu")


class RefusalsThermalQ4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = rectangle_q4(1.0, 1.0, 2, 1)
        cls.fixed = {0: 0.0, 3: 0.0}
        cls.base = {
            "conductivity_W_mK": 2.0,
            "thickness_m": 1.0,
            "fixed_temperatures": cls.fixed,
        }

    def test_huge_integers_raise_short_model_errors(self):
        huge = 10 ** 5000
        for key in ("conductivity_W_mK", "thickness_m"):
            for value in (huge, -huge):
                with self.subTest(key=key, sign=value > 0):
                    with self.assertRaises(ModelError) as caught:
                        solve_thermal_q4(
                            self.mesh, **dict(self.base, **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)
        for key, value in (
                ("heat_source_W_m3", huge),
                ("heat_source_W_m3", -huge),
                ("fixed_temperatures", {(0,): huge}),
                ("fixed_temperatures", {0: huge}),
                ("fixed_temperatures", {huge: 0.0}),
                ("nodal_fluxes_W", {0: huge}),
                ("nodal_fluxes_W", {huge: 1.0})):
            with self.subTest(key=key):
                with self.assertRaises(ModelError) as caught:
                    solve_thermal_q4(
                        self.mesh, **dict(self.base, **{key: value}))
                self.assertLess(len(str(caught.exception)), 500)
        transient_base = {
            "conductivity_W_mK": 2.0,
            "density_kg_m3": 4.0,
            "specific_heat_J_kgK": 3.0,
            "dt_s": 0.1,
            "n_steps": 2,
        }
        for key in ("conductivity_W_mK", "density_kg_m3",
                    "specific_heat_J_kgK", "thickness_m", "dt_s",
                    "n_steps"):
            for value in (huge, -huge):
                with self.subTest(transient_key=key, sign=value > 0):
                    with self.assertRaises(ModelError) as caught:
                        solve_thermal_transient_q4(
                            self.mesh, **dict(
                                transient_base, **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(ModelError) as caught:
            solve_thermal_transient_q4(
                self.mesh, **dict(
                    transient_base,
                    initial_temperatures={0: huge}))
        self.assertLess(len(str(caught.exception)), 500)

    def test_material_and_geometry_guardrails(self):
        for key, value in (
                ("conductivity_W_mK", 0.0),
                ("conductivity_W_mK", -1.0),
                ("conductivity_W_mK", math.nan),
                ("conductivity_W_mK", math.inf),
                ("conductivity_W_mK", True),
                ("conductivity_W_mK", "2.0"),
                ("thickness_m", 0.0),
                ("thickness_m", -1.0),
                ("thickness_m", math.nan),
                ("thickness_m", True),
                ("heat_source_W_m3", math.nan),
                ("heat_source_W_m3", math.inf),
                ("heat_source_W_m3", True),
                ("nodal_fluxes_W", {0: math.nan}),
                ("nodal_fluxes_W", {0: math.inf}),
                ("nodal_fluxes_W", {0: True}),
                ("fixed_temperatures", {0: math.nan}),
                ("fixed_temperatures", {0: True}),
                ("fixed_temperatures", {True: 0.0}),
                ("fixed_temperatures", "bad")):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ModelError):
                    solve_thermal_q4(self.mesh, **dict(
                        self.base, **{key: value}))
        transient_base = {
            "conductivity_W_mK": 2.0,
            "density_kg_m3": 4.0,
            "specific_heat_J_kgK": 3.0,
            "dt_s": 0.1,
            "n_steps": 2,
        }
        for key, value in (
                ("conductivity_W_mK", 0.0),
                ("density_kg_m3", 0.0),
                ("density_kg_m3", -1.0),
                ("specific_heat_J_kgK", 0.0),
                ("specific_heat_J_kgK", -1.0),
                ("thickness_m", 0.0),
                ("dt_s", 0.0),
                ("dt_s", -0.1),
                ("dt_s", math.nan),
                ("n_steps", 0),
                ("n_steps", -1),
                ("n_steps", 2001),
                ("n_steps", True),
                ("n_steps", 1.5),
                ("scheme", "theta"),
                ("scheme", None),
                ("capacity_formulation", "rowsum"),
                ("capacity_formulation", None),
                ("initial_temperatures", math.nan),
                ("initial_temperatures", True)):
            with self.subTest(transient_key=key, value=value):
                with self.assertRaises(ModelError):
                    solve_thermal_transient_q4(
                        self.mesh, **dict(
                            transient_base, **{key: value}))
        with self.assertRaises(ModelError):
            solve_thermal_q4(
                catory.rectangle(1.0, 1.0, 2, 1),
                conductivity_W_mK=1.0, fixed_temperatures=self.fixed)

    def test_quadrilateral_and_component_refusals(self):
        concave = MeshQ4(
            points=((0.0, 0.0), (2.0, 0.0), (0.5, 0.5), (2.0, 2.0)),
            cells=((0, 1, 2, 3),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_thermal_q4(
                concave, conductivity_W_mK=1.0,
                fixed_temperatures={0: 0.0})
        clockwise = MeshQ4(
            points=((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)),
            cells=((0, 1, 2, 3),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_thermal_q4(
                clockwise, conductivity_W_mK=1.0,
                fixed_temperatures={0: 0.0})
        collapsed = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
            cells=((0, 1, 2, 3),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_thermal_q4(
                collapsed, conductivity_W_mK=1.0,
                fixed_temperatures={0: 0.0})
        two_components = MeshQ4(
            points=(
                (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                (2.0, 0.0), (3.0, 0.0), (3.0, 1.0), (2.0, 1.0),
            ),
            cells=((0, 1, 2, 3), (4, 5, 6, 7)))
        with self.assertRaisesRegex(ModelError, "Dirichlet|component"):
            solve_thermal_q4(
                two_components, conductivity_W_mK=1.0,
                fixed_temperatures={0: 0.0})
        with self.assertRaisesRegex(ModelError, "Dirichlet|component"):
            solve_thermal_q4(
                self.mesh, conductivity_W_mK=1.0, fixed_temperatures={})

    def test_subnormal_and_overflow_refusals(self):
        with self.assertRaises(SolveFailed):
            solve_thermal_q4(
                self.mesh, conductivity_W_mK=1.0,
                thickness_m=1e-310,
                fixed_temperatures=self.fixed)
        with self.assertRaises(SolveFailed):
            solve_thermal_q4(
                self.mesh, conductivity_W_mK=8e-322,
                thickness_m=1.0,
                fixed_temperatures=self.fixed)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_q4(
                self.mesh, conductivity_W_mK=1.5e308,
                thickness_m=1.5e308,
                fixed_temperatures=self.fixed)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_q4(
                self.mesh, conductivity_W_mK=1.0,
                thickness_m=1.5e308,
                heat_source_W_m3=1.5e308,
                fixed_temperatures=self.fixed)

        transient = {
            "conductivity_W_mK": 2.0,
            "density_kg_m3": 4.0,
            "specific_heat_J_kgK": 3.0,
            "dt_s": 0.1,
            "n_steps": 2,
            "fixed_temperatures": self.fixed,
        }
        with self.assertRaises(SolveFailed):
            solve_thermal_transient_q4(
                self.mesh, **dict(
                    transient, density_kg_m3=8e-322))
        with self.assertRaises(SolveFailed):
            solve_thermal_transient_q4(
                self.mesh, **dict(
                    transient, specific_heat_J_kgK=1.0,
                    density_kg_m3=1.0, thickness_m=1e-310))
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_transient_q4(
                self.mesh, **dict(
                    transient, density_kg_m3=1.5e308,
                    specific_heat_J_kgK=1.5e308))
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_transient_q4(
                self.mesh, **dict(
                    transient, thickness_m=1.5e308,
                    conductivity_W_mK=1.5e308))

    def test_dense_dof_limit(self):
        mesh = rectangle_q4(1.0, 1.0, 17, 17)
        self.assertGreater(len(mesh.points) - 1, DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_thermal_q4(
                mesh, conductivity_W_mK=1.0,
                fixed_temperatures={0: 0.0})
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_thermal_transient_q4(
                mesh, conductivity_W_mK=1.0, density_kg_m3=1.0,
                specific_heat_J_kgK=1.0, fixed_temperatures={0: 0.0},
                dt_s=0.1, n_steps=1)

    def test_astra_regressions_underflow_flux_vtu_and_connectivity(self):
        # 1. Transient extreme small scale must preserve uniform 1e-170 K.
        unit_square = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            cells=((0, 1, 2, 3),),
        )
        for scheme in ("backward_euler", "crank_nicolson"):
            for formulation in ("consistent", "lumped"):
                tr = solve_thermal_transient_q4(
                    unit_square,
                    k_W_mK=1e-170,
                    rho_kg_m3=1e-170,
                    cp_J_kgK=1.0,
                    dt_s=1.0,
                    n_steps=2,
                    initial_temperature_K=1e-170,
                    scheme=scheme,
                    capacity_formulation=formulation,
                )
                for value in tr.steps[-1].temperatures_K:
                    self.assertAlmostEqual(value, 1e-170, delta=1e-182)
                self.assertLessEqual(tr.steps[-1].relative_residual, 1e-12)

        # 2. Fourier flux must not underflow when L=1e150, k=1e150, dT=1e-200.
        huge_square = MeshQ4(
            points=((0.0, 0.0), (1e150, 0.0), (1e150, 1e150), (0.0, 1e150)),
            cells=((0, 1, 2, 3),),
        )
        steady = solve_thermal_q4(
            huge_square,
            k_W_mK=1e150,
            fixed_temperatures={0: 0.0, 1: 1e-200, 2: 1e-200, 3: 0.0},
        )
        qx, qy = steady.element_fluxes_W_m2[0]
        self.assertAlmostEqual(qx, -1e-200, delta=1e-212)
        self.assertAlmostEqual(qy, 0.0, delta=1e-212)

        # 3. VTU export must refuse FIFO, directory, control chars, and be atomic
        # (preserving hardlink aliases).
        res = solve_thermal_q4(
            unit_square, k_W_mK=1.0, fixed_temperatures={0: 1.0})
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fifo = tmp / "pipe.vtu"
            os.mkfifo(fifo)
            with self.assertRaises(ModelError):
                res.write_vtu(unit_square, fifo)

            subdir = tmp / "dir.vtu"
            subdir.mkdir()
            with self.assertRaises(ModelError):
                res.write_vtu(unit_square, subdir)

            with self.assertRaises(ModelError):
                res.write_vtu(unit_square, tmp / "bad\x01name.vtu")

            with self.assertRaises(ModelError):
                res.write_vtu(unit_square, tmp / "missing" / "out.vtu")

            target = tmp / "target.vtu"
            alias = tmp / "alias.vtu"
            target.write_text("original", encoding="utf-8")
            os.link(target, alias)
            res.write_vtu(unit_square, target)
            self.assertEqual(alias.read_text(encoding="utf-8"), "original")
            self.assertIn("VTKFile", target.read_text(encoding="utf-8"))

        # 4. Missing Dirichlet connectivity must raise ModelError even for
        # subnormal conductivity.
        with self.assertRaises(ModelError):
            solve_thermal_q4(
                unit_square, k_W_mK=math.ulp(0.0), fixed_temperatures={})


class UniformThermalAliasTests(unittest.TestCase):
    """Unified *_K/*_W aliases match legacy Q4 names bit for bit."""

    @classmethod
    def setUpClass(cls):
        cls.mesh = rectangle_q4(1.0, 1.0, 3, 2)
        cls.fixed = {0: 10.0, 2: 20.0, 6: 10.0, 8: 20.0}
        cls.sources = {0: 3.0, 1: -1.5, 2: 4.0}
        cls.loads = {4: 0.75, 7: -0.25}
        cls.initial = {
            node: 300.0 + x
            for node, (x, _y) in enumerate(cls.mesh.points)
        }
        cls.steady_base = {
            "conductivity_W_mK": 2.5,
            "thickness_m": 0.4,
            "heat_source_W_m3": cls.sources,
        }
        cls.transient_base = {
            "conductivity_W_mK": 2.5,
            "density_kg_m3": 3.0,
            "specific_heat_J_kgK": 4.0,
            "thickness_m": 0.4,
            "heat_source_W_m3": cls.sources,
            "dt_s": 0.05,
            "n_steps": 3,
            "scheme": "crank_nicolson",
            "capacity_formulation": "consistent",
        }

    def test_steady_uniform_aliases_equal_legacy_bit_for_bit(self):
        legacy = solve_thermal_q4(
            self.mesh, **self.steady_base,
            fixed_temperatures=self.fixed, nodal_fluxes_W=self.loads)
        unified = solve_thermal_q4(
            self.mesh, **self.steady_base,
            fixed_temperatures_K=self.fixed,
            nodal_heat_loads_W=self.loads)
        self.assertEqual(unified, legacy)
        self.assertEqual(unified.to_dict(), legacy.to_dict())

    def test_transient_uniform_aliases_equal_legacy_bit_for_bit(self):
        legacy = solve_thermal_transient_q4(
            self.mesh, **self.transient_base,
            fixed_temperatures=self.fixed,
            initial_temperatures=self.initial,
            nodal_fluxes_W=self.loads)
        for alias_kwargs in (
                {"initial_temperatures_K": self.initial},
                {"initial_temperature_K": self.initial}):
            with self.subTest(alias=sorted(alias_kwargs)):
                unified = solve_thermal_transient_q4(
                    self.mesh, **self.transient_base,
                    fixed_temperatures_K=self.fixed,
                    nodal_heat_loads_W=self.loads,
                    **alias_kwargs)
                self.assertEqual(unified, legacy)
                self.assertEqual(unified.to_dict(), legacy.to_dict())

    def test_steady_conflicting_aliases_raise_model_error(self):
        with self.assertRaises(ModelError):
            solve_thermal_q4(
                self.mesh, **self.steady_base,
                fixed_temperatures=self.fixed,
                fixed_temperatures_K=self.fixed)
        with self.assertRaises(ModelError):
            solve_thermal_q4(
                self.mesh, **self.steady_base,
                fixed_temperatures={0: 0.0},
                fixed_temperatures_K=self.fixed)
        with self.assertRaises(ModelError):
            solve_thermal_q4(
                self.mesh, **self.steady_base,
                fixed_temperatures_K=self.fixed,
                dirichlet_temperatures=self.fixed)
        with self.assertRaises(ModelError):
            solve_thermal_q4(
                self.mesh, **self.steady_base,
                fixed_temperatures=self.fixed,
                nodal_fluxes_W=self.loads,
                nodal_heat_loads_W=self.loads)
        with self.assertRaises(ModelError):
            solve_thermal_q4(
                self.mesh, **self.steady_base,
                fixed_temperatures=self.fixed,
                nodal_fluxes_W={4: 1.0},
                nodal_heat_loads_W=self.loads)

    def test_transient_conflicting_aliases_raise_model_error(self):
        with self.assertRaises(ModelError):
            solve_thermal_transient_q4(
                self.mesh, **self.transient_base,
                fixed_temperatures=self.fixed,
                fixed_temperatures_K=self.fixed)
        with self.assertRaises(ModelError):
            solve_thermal_transient_q4(
                self.mesh, **self.transient_base,
                fixed_temperatures=self.fixed,
                initial_temperatures=self.initial,
                initial_temperatures_K=self.initial)
        with self.assertRaises(ModelError):
            solve_thermal_transient_q4(
                self.mesh, **self.transient_base,
                fixed_temperatures=self.fixed,
                initial_temperatures=self.initial,
                initial_temperature_K=self.initial)
        with self.assertRaises(ModelError):
            solve_thermal_transient_q4(
                self.mesh, **self.transient_base,
                fixed_temperatures=self.fixed,
                initial_temperatures_K=self.initial,
                initial_temperature_K=self.initial)
        with self.assertRaises(ModelError):
            solve_thermal_transient_q4(
                self.mesh, **self.transient_base,
                fixed_temperatures=self.fixed,
                initial_temperatures_K=self.initial,
                nodal_fluxes_W=self.loads,
                nodal_heat_loads_W=self.loads)
        with self.assertRaises(ModelError):
            solve_thermal_transient_q4(
                self.mesh, **self.transient_base,
                fixed_temperatures_K=self.fixed,
                dirichlet_temperatures=self.fixed)


if __name__ == "__main__":
    unittest.main()
