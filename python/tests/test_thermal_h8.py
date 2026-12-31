"""3D H8 heat conduction: steady/transient analytic, JSON/VTU and refusals."""

import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.h8 import MeshH8, box_h8  # noqa: E402
from catory.thermal_h8 import (ThermalH8Result,  # noqa: E402
                               ThermalH8TransientResult,
                               ThermalH8TransientStep, VTK_HEXAHEDRON,
                               _scaled_relative_residual,
                               solve_thermal_h8,
                               solve_thermal_transient_h8)


def end_nodes(mesh, axis=0, value=0.0):
    return {
        node: value
        for node, point in enumerate(mesh.points)
        if point[axis] == value
    }


def x_ends(mesh):
    min_x = min(point[0] for point in mesh.points)
    max_x = max(point[0] for point in mesh.points)
    return [node for node, point in enumerate(mesh.points)
            if point[0] in (min_x, max_x)]


def mid_temperature(result, mesh):
    values = [temperature
              for temperature, (x, _y, _z) in zip(result.temperatures_K,
                                                  mesh.points)
              if abs(x - 0.5) < 1e-12]
    return values[0]


class SteadyThermalH8(unittest.TestCase):
    def test_distorted_patch_linear_field_and_centroid_flux(self):
        base = box_h8(2.0, 2.0, 2.0, 2, 2, 2)
        points = list(base.points)
        interior = None
        for node, (x, y, z) in enumerate(points):
            if (x, y, z) == (1.0, 1.0, 1.0):
                points[node] = (1.12, 0.93, 1.07)
                interior = node
                break
        self.assertIsNotNone(interior)
        mesh = MeshH8(points=tuple(points), cells=base.cells)
        a, b, c, d, k = 300.0, 2.0, -3.0, 0.5, 10.0
        fixed = {
            node: a + b * x + c * y + d * z
            for node, (x, y, z) in enumerate(points)
            if node != interior
        }
        result = solve_thermal_h8(
            mesh, conductivity_W_mK=k, fixed_temperatures_K=fixed)
        self.assertEqual(result.n_nodes, 27)
        self.assertEqual(result.n_elements, 8)
        self.assertEqual(result.n_free_dofs, 1)
        self.assertLessEqual(result.relative_residual, 1e-10)
        exact = a + b * points[interior][0] + c * points[interior][1] + d * points[interior][2]
        self.assertLessEqual(abs(result.temperatures_K[interior] - exact), 1e-10)
        expected_flux = (-k * b, -k * c, -k * d)
        for flux in result.element_fluxes_W_m2:
            for got, wanted in zip(flux, expected_flux):
                self.assertLessEqual(abs(got - wanted), 1e-12)
            # Flux is defined at the centroid, not averaged node-by-node.
            self.assertEqual(len(flux), 3)
        self.assertLessEqual(
            abs(result.energy_balance_W),
            1e-10 * max(1.0, sum(abs(r) for r in result.reactions_W)))

    def test_wall_with_uniform_source_exact_profile_and_balance(self):
        L = 1.0
        width = 0.5
        k = 10.0
        q = 1000.0
        T0 = 300.0
        mesh = box_h8(L, width, width, 4, 1, 1)
        fixed = {node: T0 for node in x_ends(mesh)}
        result = solve_thermal_h8(
            mesh, conductivity_W_mK=k, fixed_temperatures_K=fixed,
            heat_source_W_m3=q)
        self.assertEqual(result.n_nodes, 20)
        self.assertEqual(result.n_elements, 4)
        self.assertEqual(result.n_free_dofs, 12)
        self.assertLessEqual(result.relative_residual, 1e-10)
        for temperature, (x, _y, _z) in zip(result.temperatures_K,
                                            mesh.points):
            expected = T0 + q * x * (L - x) / (2.0 * k)
            self.assertLessEqual(abs(temperature - expected), 1e-10)
        source_power = q * L * width * width
        reaction_power = math.fsum(result.reactions_W)
        self.assertLessEqual(abs(reaction_power + source_power),
                             1e-9 * source_power)
        self.assertLessEqual(abs(result.energy_balance_W),
                             1e-9 * source_power)
        # Per-element sources and uniform sources describe the same problem.
        mapping = solve_thermal_h8(
            mesh, conductivity_W_mK=k, fixed_temperatures_K=fixed,
            heat_source_W_m3={element: q for element in range(4)})
        sequence = solve_thermal_h8(
            mesh, conductivity_W_mK=k, fixed_temperatures_K=fixed,
            heat_source_W_m3=[q] * 4)
        self.assertEqual(result.to_dict(), mapping.to_dict())
        self.assertEqual(result.to_dict(), sequence.to_dict())
        # Centroid Fourier flux matches the analytic wall gradient.
        for element, (qx, qy, qz) in enumerate(result.element_fluxes_W_m2):
            x_centroid = (element + 0.5) / 4.0
            expected_qx = q * (x_centroid - L / 2.0)
            self.assertLessEqual(abs(qx - expected_qx), 1e-8)
            self.assertLessEqual(abs(qy), 1e-8)
            self.assertLessEqual(abs(qz), 1e-8)

    def test_nodal_fluxes_balance_and_sign(self):
        mesh = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        result = solve_thermal_h8(
            mesh, conductivity_W_mK=2.0, fixed_temperatures_K={0: 300.0},
            nodal_fluxes_W={7: 12.0})
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLessEqual(
            abs(math.fsum(result.reactions_W) + 12.0), 1e-9)
        self.assertLessEqual(abs(result.energy_balance_W), 1e-9)
        # A positive nodal power enters the solid and raises free temperatures.
        self.assertGreater(result.temperatures_K[7], 300.0)
        sequence = solve_thermal_h8(
            mesh, conductivity_W_mK=2.0, fixed_temperatures_K={0: 300.0},
            nodal_fluxes_W=[0.0] * 7 + [12.0])
        self.assertEqual(result.to_dict(), sequence.to_dict())

    def test_translation_invariance_at_2_pow_52(self):
        mesh = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        shift = float(2 ** 52)
        shifted = MeshH8(
            points=tuple((x + shift, y + shift, z + shift)
                         for x, y, z in mesh.points),
            cells=mesh.cells)
        kwargs = dict(
            conductivity_W_mK=10.0,
            fixed_temperatures_K={0: 300.0},
            heat_source_W_m3=25.0,
            nodal_fluxes_W={7: -3.0},
        )
        base = solve_thermal_h8(mesh, **kwargs)
        moved = solve_thermal_h8(shifted, **kwargs)
        self.assertEqual(base.temperatures_K, moved.temperatures_K)
        self.assertEqual(base.reactions_W, moved.reactions_W)
        self.assertEqual(base.element_fluxes_W_m2,
                         moved.element_fluxes_W_m2)
        self.assertEqual(base.energy_balance_W, moved.energy_balance_W)

        transient_kwargs = dict(
            conductivity_W_mK=10.0, density_kg_m3=10.0,
            specific_heat_J_kgK=1.0,
            fixed_temperatures_K={0: 300.0},
            initial_temperatures_K={
                node: 300.0 if node == 0 else 310.0 for node in range(8)},
            dt_s=0.1, n_steps=2, scheme="crank_nicolson")
        base_step = solve_thermal_transient_h8(mesh, **transient_kwargs)
        moved_step = solve_thermal_transient_h8(
            shifted, **transient_kwargs)
        self.assertEqual(base_step.to_dict(), moved_step.to_dict())

    def test_scheme_and_residual_scaling_helpers(self):
        for value in (1e308, 1e-310):
            residual = _scaled_relative_residual((value,), (value,))
            self.assertTrue(math.isfinite(residual))
            self.assertLessEqual(residual, 1e-10)


class TransientThermalH8(unittest.TestCase):
    L = 1.0
    k = 1.0
    rho = 1.0
    cp = 1.0
    T0 = 100.0

    def setUp(self):
        self.mesh = box_h8(self.L, 0.25, 0.25, 16, 1, 1)
        self.fixed = {node: 0.0 for node in x_ends(self.mesh)}
        self.initial = {
            node: self.T0 * math.sin(math.pi * x / self.L)
            for node, (x, _y, _z) in enumerate(self.mesh.points)
        }

    def solve(self, scheme, formulation="consistent",
              dt=0.002, n_steps=50):
        return solve_thermal_transient_h8(
            self.mesh, conductivity_W_mK=self.k,
            density_kg_m3=self.rho, specific_heat_J_kgK=self.cp,
            fixed_temperatures_K=self.fixed,
            initial_temperatures_K=self.initial,
            dt_s=dt, n_steps=n_steps, scheme=scheme,
            capacity_formulation=formulation)

    def test_bar_eigenmode_decay_both_schemes_and_capacities(self):
        alpha = self.k / (self.rho * self.cp)
        final_time = 0.002 * 50
        exact = self.T0 * math.exp(
            -alpha * (math.pi / self.L) ** 2 * final_time)
        for formulation in ("consistent", "lumped"):
            for scheme in ("crank_nicolson", "backward_euler"):
                with self.subTest(formulation=formulation, scheme=scheme):
                    result = self.solve(scheme, formulation)
                    self.assertEqual(result.scheme, scheme)
                    self.assertEqual(
                        result.capacity_formulation, formulation)
                    self.assertEqual(result.n_nodes, 68)
                    self.assertEqual(result.n_elements, 16)
                    self.assertEqual(result.n_free_dofs, 60)
                    self.assertEqual(len(result.steps), 51)
                    self.assertEqual(result.steps[0].step, 0)
                    self.assertEqual(result.steps[0].time_s, 0.0)
                    self.assertEqual(
                        result.steps[0].temperatures_K,
                        tuple(self.initial[node]
                              for node in range(result.n_nodes)))
                    previous_max = result.steps[0].max_temperature_K
                    for index, step in enumerate(result.steps):
                        self.assertEqual(step.step, index)
                        self.assertAlmostEqual(
                            step.time_s, index * result.dt_s, places=12)
                        self.assertLessEqual(
                            step.relative_residual, 1e-10)
                        self.assertLessEqual(
                            step.min_temperature_K,
                            min(step.temperatures_K))
                        self.assertLessEqual(
                            max(step.temperatures_K),
                            step.max_temperature_K)
                        if index:
                            self.assertLessEqual(
                                step.max_temperature_K, previous_max + 1e-12)
                            previous_max = step.max_temperature_K
                    got = mid_temperature(result.steps[-1], self.mesh)
                    self.assertLessEqual(abs(got - exact) / exact, 0.02)

    def test_crank_nicolson_beats_backward_euler_on_large_step(self):
        exact_time = 0.01 * 10
        exact = self.T0 * math.exp(
            -(math.pi / self.L) ** 2 * exact_time)
        errors = {}
        for scheme in ("crank_nicolson", "backward_euler"):
            result = self.solve(scheme, "consistent", dt=0.01, n_steps=10)
            got = mid_temperature(result.steps[-1], self.mesh)
            errors[scheme] = abs(got - exact) / exact
            for step in result.steps:
                self.assertLessEqual(step.relative_residual, 1e-10)
        self.assertLess(errors["crank_nicolson"], 0.01)
        self.assertLess(errors["crank_nicolson"], errors["backward_euler"])

    def test_fully_insulated_uniform_source_rises_analytically(self):
        mesh = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        q = 240.0
        rho, cp = 10.0, 2.0
        dt = 0.5
        for scheme in ("crank_nicolson", "backward_euler"):
            for formulation in ("consistent", "lumped"):
                with self.subTest(scheme=scheme, formulation=formulation):
                    result = solve_thermal_transient_h8(
                        mesh, conductivity_W_mK=1.0,
                        density_kg_m3=rho, specific_heat_J_kgK=cp,
                        fixed_temperatures_K=(),
                        initial_temperatures_K=300.0,
                        heat_source_W_m3=q,
                        dt_s=dt, n_steps=4, scheme=scheme,
                        capacity_formulation=formulation)
                    self.assertEqual(result.n_free_dofs, 8)
                    for step in result.steps:
                        expected = 300.0 + q * step.time_s / (rho * cp)
                        for value in step.temperatures_K:
                            self.assertLessEqual(abs(value - expected), 1e-10)
                        self.assertLessEqual(
                            step.relative_residual, 1e-10)

    def test_invalid_initial_step_and_parameters(self):
        base = dict(
            conductivity_W_mK=1.0, density_kg_m3=1.0,
            specific_heat_J_kgK=1.0, fixed_temperatures_K=self.fixed,
            initial_temperatures_K=0.0, dt_s=0.1, n_steps=2)
        with self.assertRaises(catory.ModelError):
            solve_thermal_transient_h8(
                self.mesh, **dict(base, scheme="forward_euler"))
        with self.assertRaises(catory.ModelError):
            solve_thermal_transient_h8(
                self.mesh, **dict(base, capacity_formulation="rowsum"))
        for bad in (0, -1, 2001, True, 1.5, 10**5000):
            with self.subTest(n_steps=bad):
                with self.assertRaises(catory.ModelError):
                    solve_thermal_transient_h8(
                        self.mesh, **dict(base, n_steps=bad))
        for bad in (0.0, -0.1, True, float("nan"), float("inf"), 10**5000):
            with self.subTest(dt_s=bad):
                with self.assertRaises(catory.ModelError):
                    solve_thermal_transient_h8(
                        self.mesh, **dict(base, dt_s=bad))
        for name in ("conductivity_W_mK", "density_kg_m3",
                     "specific_heat_J_kgK"):
            for bad in (0.0, -1.0, True, float("nan"), float("inf"), 10**5000):
                with self.subTest(name=name, value=bad):
                    with self.assertRaises(catory.ModelError):
                        solve_thermal_transient_h8(
                            self.mesh, **dict(base, **{name: bad}))


class JsonAndVtuThermalH8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        cls.result = solve_thermal_h8(
            cls.mesh, conductivity_W_mK=10.0,
            fixed_temperatures_K={0: 300.0},
            heat_source_W_m3=25.0, nodal_fluxes_W={7: -3.0})
        cls.transient = solve_thermal_transient_h8(
            cls.mesh, conductivity_W_mK=10.0, density_kg_m3=10.0,
            specific_heat_J_kgK=1.0,
            fixed_temperatures_K={0: 300.0},
            initial_temperatures_K=300.0, dt_s=0.1, n_steps=2)

    def test_dataclasses_are_frozen_and_exported(self):
        self.assertIsInstance(self.result, ThermalH8Result)
        self.assertIsInstance(self.transient, ThermalH8TransientResult)
        self.assertIsInstance(
            self.transient.steps[0], ThermalH8TransientStep)
        self.assertIs(catory.ThermalH8Result, ThermalH8Result)
        self.assertIs(catory.ThermalH8TransientResult,
                      ThermalH8TransientResult)
        self.assertIs(catory.ThermalH8TransientStep,
                      ThermalH8TransientStep)
        self.assertIs(catory.solve_thermal_h8, solve_thermal_h8)
        self.assertIs(catory.solve_thermal_transient_h8,
                      solve_thermal_transient_h8)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.temperatures_K = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.transient.steps[0].time_s = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        decoded = json.loads(json.dumps(payload, allow_nan=False))
        self.assertEqual(
            set(decoded),
            {"temperatures_K", "reactions_W", "element_fluxes_W_m2",
             "relative_residual", "energy_balance_W", "n_nodes",
             "n_elements", "n_free_dofs"})
        self.assertEqual(decoded["temperatures_K"],
                         list(self.result.temperatures_K))
        self.assertEqual(decoded["reactions_W"],
                         list(self.result.reactions_W))
        self.assertEqual(decoded["element_fluxes_W_m2"],
                         [list(row)
                          for row in self.result.element_fluxes_W_m2])
        self.assertEqual(decoded["n_nodes"], 8)
        self.assertEqual(decoded["n_elements"], 1)
        self.assertEqual(decoded["n_free_dofs"], 7)
        transient_payload = self.transient.to_dict()
        decoded_transient = json.loads(
            json.dumps(transient_payload, allow_nan=False))
        self.assertEqual(
            set(decoded_transient),
            {"steps", "dt_s", "scheme", "capacity_formulation",
             "n_nodes", "n_elements", "n_free_dofs"})
        self.assertEqual(len(decoded_transient["steps"]), 3)
        self.assertEqual(
            set(decoded_transient["steps"][0]),
            {"step", "time_s", "temperatures_K", "min_temperature_K",
             "max_temperature_K", "relative_residual"})
        # Forged non-finite fields and huge counters must not serialise.
        bad_result = dataclasses.replace(
            self.result, temperatures_K=(float("nan"),) * 8)
        with self.assertRaises(catory.ModelError):
            bad_result.to_dict()
        bad_energy = dataclasses.replace(
            self.result, energy_balance_W=float("inf"))
        with self.assertRaises(catory.ModelError):
            bad_energy.to_dict()
        for name in ("n_nodes", "n_elements", "n_free_dofs"):
            with self.assertRaises(catory.ModelError):
                dataclasses.replace(
                    self.result, **{name: 10**5000}).to_dict()
        bad_step = dataclasses.replace(
            self.transient.steps[0],
            temperatures_K=(float("nan"),) * 8)
        with self.assertRaises(catory.ModelError):
            bad_step.to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                self.transient, steps=(bad_step,)).to_dict()
        for name in ("n_nodes", "n_elements", "n_free_dofs"):
            with self.assertRaises(catory.ModelError):
                dataclasses.replace(
                    self.transient, **{name: 10**5000}).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                self.transient.steps[0], step=10**5000).to_dict()

    def test_write_vtu_type_12_and_mesh_unchanged(self):
        points_before = tuple(self.mesh.points)
        cells_before = tuple(self.mesh.cells)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "thermal.vtu"
            self.result.write_vtu(self.mesh, path)
            self.assertEqual(tuple(self.mesh.points), points_before)
            self.assertEqual(tuple(self.mesh.cells), cells_before)
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            self.assertEqual(root.attrib["type"], "UnstructuredGrid")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertEqual(piece.attrib["NumberOfPoints"], "8")
            self.assertEqual(piece.attrib["NumberOfCells"], "1")
            arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(arrays["types"].text.split(),
                             [str(VTK_HEXAHEDRON)] * 1)
            self.assertEqual(VTK_HEXAHEDRON, 12)
            self.assertEqual(arrays["offsets"].text.split(), ["8"])
            self.assertEqual(
                arrays["connectivity"].text.split(),
                [str(node) for node in self.mesh.cells[0]])
            point_arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./PointData/DataArray")}
            self.assertIn("temperature_K", point_arrays)
            self.assertIn("reaction_W", point_arrays)
            self.assertEqual(
                [float(value)
                 for value in point_arrays["temperature_K"].text.split()],
                list(self.result.temperatures_K))
            cell_arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./CellData/DataArray")}
            self.assertIn("heat_flux_W_m2", cell_arrays)
            flux_array = cell_arrays["heat_flux_W_m2"]
            self.assertEqual(
                flux_array.attrib["NumberOfComponents"], "3")
            self.assertEqual(
                [float(value) for value in flux_array.text.split()],
                list(self.result.element_fluxes_W_m2[0]))
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(
                    catory.rectangle(1.0, 1.0, 2, 1), path)
            other = box_h8(2.0, 1.0, 1.0, 2, 1, 1)
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(other, path)

    def test_write_vtu_refuses_symlinks_and_heavy_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real_file = root / "keep.txt"
            real_file.write_text("do not touch", encoding="utf-8")
            link = root / "out.vtu"
            link.symlink_to(real_file)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, link)
            self.assertEqual(
                real_file.read_text(encoding="utf-8"), "do not touch")
            real_dir = root / "real"
            real_dir.mkdir()
            linked_dir = root / "linked"
            linked_dir.symlink_to(real_dir)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, linked_dir / "thermal.vtu")
            self.assertEqual(list(real_dir.iterdir()), [])
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock"))
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock/sub/thermal.vtu"))


class RefusalsThermalH8(unittest.TestCase):
    def setUp(self):
        self.cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        self.base = dict(
            conductivity_W_mK=10.0,
            fixed_temperatures_K={0: 300.0},
            heat_source_W_m3=0.0,
            nodal_fluxes_W=None)
        self.transient_base = dict(
            conductivity_W_mK=10.0, density_kg_m3=1000.0,
            specific_heat_J_kgK=500.0,
            fixed_temperatures_K={0: 300.0},
            initial_temperatures_K=300.0,
            heat_source_W_m3=0.0, nodal_fluxes_W=None,
            dt_s=1.0, n_steps=2, scheme="backward_euler",
            capacity_formulation="consistent")

    def test_invalid_steady_parameters_and_fields(self):
        cases = [
            ("conductivity_W_mK", 0.0), ("conductivity_W_mK", -1.0),
            ("conductivity_W_mK", True), ("conductivity_W_mK", 1 + 2j),
            ("conductivity_W_mK", "10"), ("conductivity_W_mK", None),
            ("conductivity_W_mK", float("nan")),
            ("conductivity_W_mK", float("inf")),
            ("conductivity_W_mK", -float("inf")),
            ("heat_source_W_m3", True), ("heat_source_W_m3", None),
            ("heat_source_W_m3", "10"), ("heat_source_W_m3", "bad"),
            ("heat_source_W_m3", float("nan")),
            ("heat_source_W_m3", float("inf")),
            ("heat_source_W_m3", [1.0, 2.0]),
            ("heat_source_W_m3", {1: 1.0}),
            ("nodal_fluxes_W", True), ("nodal_fluxes_W", "10"),
            ("nodal_fluxes_W", [1.0]), ("nodal_fluxes_W", {8: 1.0}),
            ("nodal_fluxes_W", {0: float("nan")}),
            ("fixed_temperatures_K", None),
            ("fixed_temperatures_K", "0"),
            ("fixed_temperatures_K", {0: float("nan")}),
            ("fixed_temperatures_K", {8: 300.0}),
            ("fixed_temperatures_K", {True: 300.0}),
            ("fixed_temperatures_K", [(0,)]),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaises(catory.ModelError):
                    solve_thermal_h8(
                        self.cube, **dict(self.base, **{name: value}))

    def test_inverted_h8_at_vertex_refused(self):
        points = list(self.cube.points)
        points[0] = (2.0, 2.0, 2.0)
        moved = MeshH8(points=tuple(points), cells=self.cube.cells)
        with self.assertRaisesRegex(
                catory.ModelError,
                "Jacobian|degenerate|inverted|concave"):
            solve_thermal_h8(moved, **self.base)
        with self.assertRaisesRegex(
                catory.ModelError,
                "Jacobian|degenerate|inverted|concave"):
            solve_thermal_transient_h8(
                moved, **self.transient_base)

    def test_empty_dirichlet_and_component_without_dirichlet(self):
        with self.assertRaisesRegex(catory.ModelError, "Dirichlet"):
            solve_thermal_h8(
                self.cube, **dict(self.base, fixed_temperatures_K={}))
        points = list(self.cube.points) + [
            (x + 2.0, y, z) for x, y, z in self.cube.points]
        cells = tuple(self.cube.cells) + tuple(
            tuple(node + 8 for node in cell) for cell in self.cube.cells)
        two = MeshH8(points=tuple(points), cells=cells)
        with self.assertRaisesRegex(catory.ModelError, "component|Dirichlet"):
            solve_thermal_h8(
                two, **dict(self.base, fixed_temperatures_K={0: 300.0}))
        # A transient problem is anchored by its capacity matrix, so a
        # component without Dirichlet is allowed and decoupled cleanly.
        transient = solve_thermal_transient_h8(
            two, **dict(self.transient_base,
                        fixed_temperatures_K={0: 300.0},
                        initial_temperatures_K=300.0))
        self.assertEqual(transient.n_free_dofs, 15)
        # One Dirichlet node in each component makes the steady problem
        # solvable.
        result = solve_thermal_h8(
            two, **dict(self.base, fixed_temperatures_K={0: 300.0, 8: 300.0}))
        self.assertEqual(result.n_free_dofs, 14)

    def test_huge_integers_raise_model_error_without_huge_message(self):
        huge = 10 ** 5000
        for key in ("conductivity_W_mK", "heat_source_W_m3",
                    "fixed_temperatures_K", "nodal_fluxes_W"):
            if key == "fixed_temperatures_K":
                values = [{0: huge}, {0: -huge}, {huge: 300.0},
                          {-huge: 300.0}]
            elif key == "nodal_fluxes_W":
                values = [{0: huge}, {0: -huge}, {huge: 1.0},
                          {-huge: 1.0}]
            else:
                values = [huge, -huge]
            for value in values:
                with self.subTest(key=key, value=type(value).__name__):
                    with self.assertRaises(catory.ModelError) as caught:
                        solve_thermal_h8(
                            self.cube, **dict(self.base, **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)
        for key in ("conductivity_W_mK", "density_kg_m3",
                    "specific_heat_J_kgK", "fixed_temperatures_K",
                    "initial_temperatures_K", "heat_source_W_m3",
                    "nodal_fluxes_W", "dt_s", "n_steps", "scheme",
                    "capacity_formulation"):
            if key in ("scheme", "capacity_formulation"):
                values = [huge, -huge]
            elif key in ("fixed_temperatures_K", "initial_temperatures_K",
                         "nodal_fluxes_W", "heat_source_W_m3"):
                values = [{0: huge}, {0: -huge}, {huge: 1.0},
                          {-huge: 1.0}]
            else:
                values = [huge, -huge]
            for value in values:
                with self.subTest(transient=key,
                                  value=type(value).__name__):
                    with self.assertRaises(catory.ModelError) as caught:
                        solve_thermal_transient_h8(
                            self.cube,
                            **dict(self.transient_base, **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)

    def test_subnormal_conductivity_and_capacity_refused(self):
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|subnormal"):
            solve_thermal_h8(
                self.cube, **dict(self.base, conductivity_W_mK=1e-310))
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|subnormal"):
            # k * L is subnormal for a tiny 1e-3 cube even with k = 1e-300.
            tiny_mesh = MeshH8(
                points=tuple((x * 1e-3, y * 1e-3, z * 1e-3)
                             for x, y, z in self.cube.points),
                cells=self.cube.cells)
            solve_thermal_h8(
                tiny_mesh, **dict(self.base,
                                  conductivity_W_mK=1e-300))
        for density, cp in ((1e-322, 1.0), (1e-310, 1.0), (1.0, 1e-310)):
            with self.subTest(density=density, cp=cp):
                with self.assertRaisesRegex(
                        catory.SolveFailed, "capacity|subnormal"):
                    solve_thermal_transient_h8(
                        self.cube,
                        **dict(self.transient_base,
                               density_kg_m3=density,
                               specific_heat_J_kgK=cp))

    def test_overflow_at_1_5e308_refused(self):
        long_mesh = box_h8(2.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|overflow|finite"):
            solve_thermal_h8(
                long_mesh, **dict(self.base,
                                  conductivity_W_mK=1.5e308))
        with self.assertRaisesRegex(
                catory.SolveFailed, "capacity|overflow|finite"):
            solve_thermal_transient_h8(
                long_mesh,
                **dict(self.transient_base, density_kg_m3=1.5e308,
                       specific_heat_J_kgK=2.0))
        with self.assertRaisesRegex(
                catory.SolveFailed, "overflow|finite|balance|reaction"):
            source_mesh = box_h8(2.0, 1.0, 1.0, 2, 1, 1)
            solve_thermal_h8(
                source_mesh,
                **dict(self.base,
                       fixed_temperatures_K={
                           node: 300.0
                           for node, (x, _y, _z)
                           in enumerate(source_mesh.points)
                           if x in (0.0, 2.0)},
                       heat_source_W_m3=1.5e308))

    def test_dense_dof_limit_300(self):
        big = box_h8(1.0, 1.0, 1.0, 7, 7, 7)
        with self.assertRaisesRegex(catory.ModelError, "300"):
            solve_thermal_h8(
                big, **dict(self.base, fixed_temperatures_K={0: 300.0}))
        with self.assertRaisesRegex(catory.ModelError, "300"):
            solve_thermal_transient_h8(
                big,
                **dict(self.transient_base,
                       fixed_temperatures_K={0: 300.0}))

    def test_too_many_steps_and_invalid_mesh(self):
        with self.assertRaises(catory.ModelError):
            solve_thermal_transient_h8(
                self.cube, **dict(self.transient_base, n_steps=2001))
        with self.assertRaises(catory.ModelError):
            solve_thermal_h8(
                catory.rectangle(1.0, 1.0, 2, 1), **self.base)
        with self.assertRaises(catory.ModelError):
            solve_thermal_h8("mesh", **self.base)

    def test_astra_regressions_underflow_steady_transient_flux_and_vtu(self):
        cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)

        # 1. Transient extreme small scale must preserve uniform 1e-170 K.
        for scheme in ("backward_euler", "crank_nicolson"):
            for formulation in ("consistent", "lumped"):
                tr = solve_thermal_transient_h8(
                    cube,
                    conductivity_W_mK=1e-170,
                    density_kg_m3=1e-170,
                    specific_heat_J_kgK=1.0,
                    initial_temperatures_K=1e-170,
                    dt_s=1.0,
                    n_steps=2,
                    scheme=scheme,
                    capacity_formulation=formulation,
                )
                for value in tr.steps[-1].temperatures_K:
                    self.assertAlmostEqual(value, 1e-170, delta=1e-182)
                self.assertLessEqual(tr.steps[-1].relative_residual, 1e-12)

        # 2. Steady extreme small scale must preserve uniform 1e-170 K.
        steady = solve_thermal_h8(
            cube,
            conductivity_W_mK=1e-170,
            fixed_temperatures_K={0: 1e-170},
        )
        for value in steady.temperatures_K:
            self.assertAlmostEqual(value, 1e-170, delta=1e-182)
        self.assertLessEqual(steady.relative_residual, 1e-12)

        # 3. Atomic and non-blocking VTU export (hardlink preserved, FIFO/dir/
        # control chars refused).
        res = solve_thermal_h8(
            cube, conductivity_W_mK=1.0, fixed_temperatures_K={0: 1.0})
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            target = tmp / "a.vtu"
            alias = tmp / "b.vtu"
            target.write_bytes(b"old")
            os.link(target, alias)
            res.write_vtu(cube, target)
            self.assertEqual(alias.read_bytes(), b"old")
            self.assertIn("VTKFile", target.read_text(encoding="utf-8"))

            fifo = tmp / "fifo.vtu"
            os.mkfifo(fifo)
            with self.assertRaises(catory.ModelError):
                res.write_vtu(cube, fifo)

            subdir = tmp / "dir.vtu"
            subdir.mkdir()
            with self.assertRaises(catory.ModelError):
                res.write_vtu(cube, subdir)

            with self.assertRaises(catory.ModelError):
                res.write_vtu(cube, tmp / "bad\x01.vtu")

            with self.assertRaises(catory.ModelError):
                res.write_vtu(cube, tmp / "missing" / "out.vtu")

        # 4. Subnormal temperature difference with huge k must not underflow.
        ulp_res = solve_thermal_h8(
            cube,
            conductivity_W_mK=1e150,
            fixed_temperatures_K={
                i: math.ulp(0.0) if x else 0.0
                for i, (x, _y, _z) in enumerate(cube.points)
            },
        )
        qx, qy, qz = ulp_res.element_fluxes_W_m2[0]
        expected_qx = -math.ldexp(
            math.frexp(1e150)[0] * math.frexp(math.ulp(0.0))[0],
            math.frexp(1e150)[1] + math.frexp(math.ulp(0.0))[1],
        )
        self.assertAlmostEqual(qx, expected_qx, delta=abs(expected_qx) * 1e-12)
        self.assertAlmostEqual(qy, 0.0, delta=abs(expected_qx) * 1e-12)
        self.assertAlmostEqual(qz, 0.0, delta=abs(expected_qx) * 1e-12)


if __name__ == "__main__":
    unittest.main()
