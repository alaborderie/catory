"""Materials, reusable cell groups and their model-file serialization."""

import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402

REL = 1e-7


class Case(unittest.TestCase):
    def close(self, got, expected, scale):
        self.assertEqual(len(got), len(expected))
        for g, e in zip(got, expected):
            self.assertLessEqual(abs(g - e), REL * scale, f"{got} != {expected}")


class MaterialValues(unittest.TestCase):
    def test_immutable_shareable_si_values(self):
        steel = catory.Material(conductivity=30.0, young=210e9, poisson=0.30, alpha=12e-6)
        same = catory.Material(conductivity=30, young=210e9, poisson=0.3, alpha=1.2e-5)
        self.assertEqual(steel, same)
        self.assertEqual(hash(steel), hash(same))
        self.assertEqual((steel.conductivity, steel.young, steel.poisson, steel.alpha),
                         (30.0, 210e9, 0.3, 12e-6))
        with self.assertRaises(AttributeError):
            steel.young = 1.0
        thermal_only = catory.Material(conductivity=2.5)
        self.assertEqual(thermal_only.conductivity, 2.5)
        self.assertIsNone(thermal_only.young)
        self.assertIsNone(thermal_only.alpha)

    def test_invalid_values_are_refused(self):
        bad = [
            {}, {"conductivity": 0}, {"conductivity": -1}, {"conductivity": math.nan},
            {"conductivity": math.inf}, {"conductivity": True}, {"conductivity": "1"},
            {"young": 1e9}, {"poisson": 0.3}, {"young": 0, "poisson": 0.3},
            {"young": -1e9, "poisson": 0.3}, {"young": 1e9, "poisson": -1},
            {"young": 1e9, "poisson": 0.5}, {"young": 1e9, "poisson": math.nan},
            {"young": 1e9, "poisson": 0.3, "alpha": math.inf},
            {"alpha": 1e-5}, {"conductivity": 1, "alpha": 1e-5},
        ]
        for arguments in bad:
            with self.subTest(arguments=arguments):
                with self.assertRaises(catory.ModelError):
                    catory.Material(**arguments)


class CellGroupValues(unittest.TestCase):
    def test_reusable_sorted_immutable_group(self):
        mesh = catory.rectangle(1.0, 1.0, 2, 2)
        group = mesh.cell_group([5, 1, 3])
        self.assertIsInstance(group, catory.CellGroup)
        self.assertIs(group.mesh, mesh)
        self.assertEqual(group.cells, (1, 3, 5))
        self.assertEqual(list(group), [1, 3, 5])
        self.assertEqual(len(group), 3)
        self.assertEqual(group, catory.CellGroup(mesh, (1, 3, 5)))
        self.assertEqual(hash(group), hash(catory.CellGroup(mesh, [5, 3, 1])))
        with self.assertRaises(AttributeError):
            group.cells = (0,)
        other = catory.rectangle(1.0, 1.0, 2, 2)
        self.assertNotEqual(group, other.cell_group([1, 3, 5]))

    def test_invalid_groups_are_refused(self):
        mesh = catory.rectangle(1.0, 1.0, 1, 1)
        count = len(mesh.cells)
        bad = [
            lambda: mesh.cell_group([]),
            lambda: mesh.cell_group([0, 0]),
            lambda: mesh.cell_group([-1]),
            lambda: mesh.cell_group([count]),
            lambda: mesh.cell_group([True]),
            lambda: mesh.cell_group([1.5]),
            lambda: mesh.cell_group("01"),
            lambda: mesh.cell_group(3),
            lambda: catory.CellGroup("mesh", [0]),
        ]
        for call in bad:
            with self.assertRaises(catory.ModelError):
                call()
        with self.assertRaisesRegex(catory.ModelError, "duplicate cell index"):
            mesh.cell_group([1, 0, 1])


def layer_groups(mesh, ymid):
    lower, upper = [], []
    for cell, nodes in enumerate(mesh.cells):
        y = sum(mesh.points[n][1] for n in nodes) / len(nodes)
        (lower if y < ymid else upper).append(cell)
    return mesh.cell_group(lower), mesh.cell_group(upper)


class ThermalMaterials(Case):
    def test_bilayer_t3_and_t4_real_solves(self):
        steel = catory.Material(conductivity=10.0, young=210e9, poisson=0.30, alpha=12e-6)
        insulation = catory.Material(conductivity=30.0, young=70e9, poisson=0.33, alpha=24e-6)
        cases = []
        mesh3 = catory.rectangle(0.4, 0.2, 2, 2)
        model3 = catory.ThermalModel(mesh3, 99.0, thickness=0.01, temperature_unit="degC")
        low3, high3 = layer_groups(mesh3, 0.1)
        model3.assign_material(low3, steel)
        model3.assign_material(high3, insulation)
        cases.append(("T3", mesh3, model3, low3, high3, 0.01))

        mesh4 = catory.box(0.4, 0.2, 0.1, 1, 2, 1)
        model4 = catory.ThermalModel(mesh4, 10.0, temperature_unit="degC")
        low4, high4 = layer_groups(mesh4, 0.1)
        # Only the top layer is overridden; the global conductivity serves below.
        model4.assign_material(high4, insulation)
        cases.append(("T4", mesh4, model4, low4, high4, None))

        for name, mesh, model, low, high, thickness in cases:
            with self.subTest(name), self.subTest(method="cg"):
                model.temperature("ymin", 100.0)
                model.temperature("ymax", 20.0)
                model.flux("ymin", 6000.0)
                text = model.to_text()
                self.assertIn("conductivity ", text)
                self.assertIn(f"conductivity {model.conductivity!r}", text)
                expected = {cell + 1: (steel if cell in low else insulation).conductivity
                            for cell in range(len(mesh.cells))}
                lines = [line for line in text.splitlines()
                         if line.startswith("conductivity_element ")]
                self.assertEqual(len(lines), len(expected) if name == "T3" else len(high))
                for line in lines:
                    _, element, value = line.split()
                    self.assertEqual(float(value), expected[int(element)])
                result = model.solve()
                area = 0.4 * (thickness if thickness is not None else 0.1)
                self.close((result.energy["boundary_flux_W"],), (6000.0 * area,),
                           6000.0 * area)
                self.assertLessEqual(abs(result.energy["imbalance_W"]),
                                     REL * 6000.0 * area)
                self.close((result.energy["reaction_W"],), (-6000.0 * area,),
                           6000.0 * area)
                for (_, y, *_), temperature in zip(mesh.points, result.temperature):
                    exact = 100.0 - 600.0 * y if y <= 0.1 else 40.0 - 200.0 * (y - 0.1)
                    self.assertLessEqual(abs(temperature - exact), REL * 100.0)
                    if math.isclose(y, 0.1):
                        self.assertLessEqual(abs(temperature - 40.0), REL * 100.0)
                for flux in result.flux:
                    if mesh.dim == 2:
                        self.close(flux, (0.0, 6000.0), 6000.0)
                    else:
                        self.close(flux, (0.0, 6000.0, 0.0), 6000.0)
                direct = model.solve(direct=True)
                self.close(direct.temperature, result.temperature, 100.0)
                self.close([v for q in direct.flux for v in q],
                           [v for q in result.flux for v in q], 6000.0)

    def test_groups_and_materials_are_substitutable(self):
        mesh = catory.rectangle(0.4, 0.2, 2, 2)
        lower, upper = layer_groups(mesh, 0.1)
        first = catory.Material(conductivity=10.0)
        second = catory.Material(conductivity=30.0)
        interface = []
        for low_material, high_material, expected_interface in (
                (first, second, 40.0), (second, first, 80.0)):
            model = catory.ThermalModel(mesh, 1.0, thickness=0.01, temperature_unit="degC")
            model.assign_material(lower, low_material)
            model.assign_material(upper, high_material)
            model.temperature("ymin", 100.0)
            model.temperature("ymax", 20.0)
            result = model.solve()
            found = [t for (_, y), t in zip(mesh.points, result.temperature)
                     if math.isclose(y, 0.1)]
            self.assertEqual(len(found), 3)
            interface.append((sum(found) / len(found), expected_interface))
        for got, want in interface:
            self.assertLessEqual(abs(got - want), REL * 100.0)

    def test_thermal_conflicts_duplicates_and_rejections_are_atomic(self):
        mesh = catory.rectangle(0.4, 0.2, 2, 2)
        other = catory.rectangle(0.4, 0.2, 1, 1)
        lower, upper = layer_groups(mesh, 0.1)
        a = catory.Material(conductivity=10.0)
        b = catory.Material(conductivity=30.0)
        mechanical_only = catory.Material(young=210e9, poisson=0.3)
        model = catory.ThermalModel(mesh, 5.0, thickness=0.01)
        model.assign_material(lower, a)
        before = model.to_text()
        # Repeating the same material overlaps idempotently without duplicate lines.
        model.assign_material(lower, catory.Material(conductivity=10.0))
        self.assertEqual(model.to_text(), before)
        overlap = mesh.cell_group([min(lower), max(upper)])
        for call in (
                lambda: model.assign_material(lower, b),
                lambda: model.assign_material(overlap, b),
                lambda: model.assign_material(upper, mechanical_only),
                lambda: model.assign_material(other.cell_group([0]), b),
                lambda: model.assign_material([0], b),
                lambda: model.assign_material(upper, {"conductivity": 3.0}),
        ):
            with self.subTest(call=call):
                with self.assertRaises(catory.ModelError):
                    call()
                self.assertEqual(model.to_text(), before)


class PlaneMaterials(Case):
    def thermal_result(self, mesh, value=30.0, unit="degC"):
        return catory.ThermalResult(
            mesh=mesh, temperature=[value] * len(mesh.points),
            reaction=[0.0] * len(mesh.points), flux=[(0.0, 0.0)] * len(mesh.cells),
            temperature_unit=unit, iterations=0, residual=0.0,
            energy={"source_W": 0.0, "boundary_flux_W": 0.0, "reaction_W": 0.0,
                    "imbalance_W": 0.0},
            method="cg", factor_bytes=0)

    def test_serialization_global_values_and_expansion_activation(self):
        mesh = catory.rectangle(0.4, 0.2, 2, 2)
        lower, upper = layer_groups(mesh, 0.1)
        steel = catory.Material(conductivity=30.0, young=210e9, poisson=0.30, alpha=12e-6)
        alu = catory.Material(young=70e9, poisson=0.33)
        plane = catory.PlaneModel(mesh, 210e9, 0.30, thickness=0.01)
        plane.assign_material(lower, steel)
        plane.assign_material(upper, alu)
        text = plane.to_text()
        self.assertIn("material 210000000000.0 0.3", text)
        self.assertNotIn("expansion", text)
        lines = [line for line in text.splitlines() if line.startswith("material_element ")]
        expected = []
        for cell in sorted(lower):
            expected.append(f"material_element {cell + 1} 210000000000.0 0.3")
        for cell in sorted(upper):
            expected.append(f"material_element {cell + 1} 70000000000.0 0.33")
        self.assertEqual(sorted(lines), sorted(expected))
        self.assertEqual(len(lines), len(mesh.cells))
        self.assertEqual(len({line.split()[1] for line in lines}), len(mesh.cells))
        self.assertTrue(all(int(line.split()[1]) >= 1 for line in lines))

        thermal = self.thermal_result(mesh)
        before = plane.to_text()
        # alpha omitted: every cell needs a material alpha; alu has none.
        with self.assertRaisesRegex(catory.ModelError, "every cell"):
            plane.thermal_expansion(thermal, reference=20.0, unit="degC")
        self.assertEqual(plane.to_text(), before)

        # Scalar alpha is the global fallback; materials with alpha override it.
        plane.thermal_expansion(thermal, alpha=5e-6, reference=20.0, unit="degC")
        text = plane.to_text()
        self.assertIn("expansion 5e-06 20.0", text)
        expansion = [line for line in text.splitlines()
                     if line.startswith("expansion_element ")]
        self.assertEqual(expansion, [f"expansion_element {cell + 1} 1.2e-05"
                                     for cell in sorted(lower)])
        self.assertIn("temperature 1 30.0", text)

    def test_per_material_alpha_requires_full_coverage(self):
        mesh = catory.rectangle(0.4, 0.2, 2, 2)
        lower, upper = layer_groups(mesh, 0.1)
        steel = catory.Material(conductivity=30.0, young=210e9, poisson=0.30, alpha=12e-6)
        copper = catory.Material(young=110e9, poisson=0.34, alpha=17e-6)
        plane = catory.PlaneModel(mesh, 210e9, 0.30, thickness=0.01)
        plane.assign_material(lower, steel)
        plane.assign_material(upper, copper)
        thermal = self.thermal_result(mesh, value=30.0, unit="degC")
        plane.thermal_expansion(thermal, reference=293.15, unit="K")
        text = plane.to_text()
        # The global expansion line is mandatory even when every cell is local.
        self.assertIn("expansion 1.2e-05 293.15", text)
        self.assertIn("temperature 1 303.15", text)
        expansion = {int(line.split()[1]): float(line.split()[2])
                     for line in text.splitlines()
                     if line.startswith("expansion_element ")}
        self.assertEqual(len(expansion), len(mesh.cells))
        self.assertEqual(set(expansion), set(range(1, len(mesh.cells) + 1)))
        for cell in lower:
            self.assertEqual(expansion[cell + 1], 12e-6)
        for cell in upper:
            self.assertEqual(expansion[cell + 1], 17e-6)

    def test_reuse_same_group_and_material_across_models(self):
        mesh = catory.rectangle(0.4, 0.2, 2, 2)
        lower, _ = layer_groups(mesh, 0.1)
        shared = catory.Material(conductivity=30.0, young=210e9, poisson=0.30, alpha=12e-6)
        thermal = catory.ThermalModel(mesh, 1.0, thickness=0.01)
        plane = catory.PlaneModel(mesh, 1000.0, 0.0, thickness=0.01)
        thermal.assign_material(lower, shared)
        plane.assign_material(lower, shared)
        element_lines = [line for line in thermal.to_text().splitlines()
                         if line.startswith("conductivity_element ")]
        material_lines = [line for line in plane.to_text().splitlines()
                          if line.startswith("material_element ")]
        self.assertEqual(len(element_lines), len(lower))
        self.assertEqual(len(material_lines), len(lower))
        self.assertEqual([line.split()[1] for line in material_lines],
                         [str(cell + 1) for cell in sorted(lower)])

    def test_plane_conflicts_duplicates_and_rejections_are_atomic(self):
        mesh = catory.rectangle(0.4, 0.2, 2, 2)
        other = catory.rectangle(0.4, 0.2, 1, 1)
        lower, upper = layer_groups(mesh, 0.1)
        a = catory.Material(young=210e9, poisson=0.30, alpha=12e-6)
        b = catory.Material(young=70e9, poisson=0.33)
        thermal_only = catory.Material(conductivity=10.0)
        plane = catory.PlaneModel(mesh, 1000.0, 0.0, thickness=0.01)
        plane.assign_material(lower, a)
        before = plane.to_text()
        plane.assign_material(lower, catory.Material(young=210e9, poisson=0.30, alpha=12e-6))
        self.assertEqual(plane.to_text(), before)
        self.assertEqual(sum(1 for line in plane.to_text().splitlines()
                             if line.startswith("material_element ")), len(lower))
        overlap = mesh.cell_group([min(lower), max(upper)])
        for call in (
                lambda: plane.assign_material(lower, b),
                lambda: plane.assign_material(overlap, b),
                lambda: plane.assign_material(upper, thermal_only),
                lambda: plane.assign_material(other.cell_group([0]), b),
                lambda: plane.assign_material(lower, catory.Material()),
        ):
            with self.subTest(call=call):
                with self.assertRaises(catory.ModelError):
                    call()
                self.assertEqual(plane.to_text(), before)


if __name__ == "__main__":
    unittest.main()
