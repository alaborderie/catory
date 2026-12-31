"""Materials, reusable cell groups and their model-file serialization."""

import dataclasses
import json
import math
import sys
import unittest
from decimal import Decimal
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import materials as material_module  # noqa: E402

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


def _relative_error(actual, expected):
    if expected == 0.0:
        return abs(actual)
    return abs(actual - expected) / abs(expected)


class EngineeringMaterialCase(unittest.TestCase):
    def assertNormal(self, value, *, allow_zero=False):
        self.assertIs(type(value), float)
        self.assertTrue(math.isfinite(value), value)
        if value == 0.0:
            self.assertTrue(allow_zero)
            return
        self.assertGreaterEqual(abs(value), sys.float_info.min)

    def assertRelative(self, actual, expected, tolerance=1e-14):
        self.assertLessEqual(
            _relative_error(actual, expected), tolerance,
            f"{actual!r} != {expected!r}")

    def check_elastic_constants(self, material):
        self.assertIsInstance(material, catory.EngineeringMaterial)
        self.assertIsInstance(material.name, str)
        self.assertTrue(material.name)
        self.assertLessEqual(len(material.name), 128)
        for field, value in (
                ("young_Pa", material.young_Pa),
                ("shear_modulus_Pa", material.shear_modulus_Pa),
                ("bulk_modulus_Pa", material.bulk_modulus_Pa),
                ("density_kg_m3", material.density_kg_m3),
                ("conductivity_W_mK", material.conductivity_W_mK),
                ("specific_heat_J_kgK", material.specific_heat_J_kgK)):
            with self.subTest(field=field):
                self.assertNormal(value)
                self.assertGreater(value, 0.0)
        self.assertNormal(material.poisson, allow_zero=True)
        self.assertGreater(material.poisson, -1.0)
        self.assertLess(material.poisson, 0.5)
        self.assertNormal(material.lame_lambda_Pa, allow_zero=True)
        self.assertNormal(material.thermal_expansion_1_K, allow_zero=True)
        self.assertGreaterEqual(material.thermal_expansion_1_K, 0.0)
        if material.yield_stress_Pa is not None:
            self.assertNormal(material.yield_stress_Pa)
            self.assertGreater(material.yield_stress_Pa, 0.0)
        E = material.young_Pa
        nu = material.poisson
        G = material.shear_modulus_Pa
        K = material.bulk_modulus_Pa
        lam = material.lame_lambda_Pa
        self.assertRelative(E, 2.0 * G * (1.0 + nu))
        self.assertRelative(E, 3.0 * K * (1.0 - 2.0 * nu))
        self.assertRelative(lam, K - (2.0 / 3.0) * G)


class TestEngineeringMaterialPresets(EngineeringMaterialCase):
    PRESETS = (
        ("STEEL_S355", 210e9, 0.30, 7850.0, 45.0, 460.0, 12e-6, 355e6),
        ("ALUMINUM_6061_T6", 69e9, 0.33, 2700.0, 167.0, 896.0, 23.6e-6,
         276e6),
        ("TITANIUM_TI6AL4V", 113.8e9, 0.342, 4430.0, 6.7, 526.0, 8.6e-6,
         880e6),
        ("CONCRETE_C30_37", 33e9, 0.20, 2400.0, 1.7, 880.0, 10e-6, None),
        ("COPPER_C11000", 117e9, 0.34, 8940.0, 391.0, 385.0, 16.5e-6,
         70e6),
        ("GLASS_SODA_LIME", 72e9, 0.23, 2500.0, 1.0, 840.0, 8.5e-6, None),
    )

    def test_preset_values_identities_and_blood_conversion(self):
        for (attr, E, nu, rho, k, cp, alpha, yield_stress) in self.PRESETS:
            with self.subTest(preset=attr):
                material = getattr(catory, attr)
                self.assertIsInstance(
                    material, catory.EngineeringMaterial)
                self.check_elastic_constants(material)
                self.assertEqual(material.young_Pa, E)
                self.assertEqual(material.poisson, nu)
                self.assertEqual(material.density_kg_m3, rho)
                self.assertEqual(material.conductivity_W_mK, k)
                self.assertEqual(material.specific_heat_J_kgK, cp)
                self.assertEqual(material.thermal_expansion_1_K, alpha)
                self.assertEqual(material.yield_stress_Pa, yield_stress)
                blood = material.to_blood_material()
                self.assertIsInstance(blood, catory.Material)
                self.assertEqual(blood.young, material.young_Pa)
                self.assertEqual(blood.poisson, material.poisson)
                self.assertIsNone(blood.conductivity)
                self.assertIsNone(blood.alpha)

    def test_preset_to_dict_is_strict_json(self):
        expected_keys = {
            "name", "young_Pa", "poisson", "shear_modulus_Pa",
            "bulk_modulus_Pa", "lame_lambda_Pa", "density_kg_m3",
            "conductivity_W_mK", "specific_heat_J_kgK",
            "thermal_expansion_1_K", "yield_stress_Pa",
        }
        for attr, *_ in self.PRESETS:
            with self.subTest(preset=attr):
                material = getattr(catory, attr)
                data = material.to_dict()
                self.assertEqual(set(data), expected_keys)
                self.assertEqual(data["name"], material.name)
                for key in expected_keys - {
                        "name", "yield_stress_Pa"}:
                    self.assertIs(type(data[key]), float)
                if data["yield_stress_Pa"] is not None:
                    self.assertIs(type(data["yield_stress_Pa"]), float)
                encoded = json.dumps(data, allow_nan=False, sort_keys=True)
                self.assertEqual(json.loads(encoded), data)

    def test_preset_public_exports_are_unique(self):
        names = (
            "EngineeringMaterial", "material_from_young_poisson",
            "material_from_lame", "material_from_bulk_shear",
            "STEEL_S355", "ALUMINUM_6061_T6", "TITANIUM_TI6AL4V",
            "CONCRETE_C30_37", "COPPER_C11000", "GLASS_SODA_LIME",
        )
        self.assertEqual(len(catory.__all__), len(set(catory.__all__)))
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, catory.__all__)
                self.assertIs(getattr(catory, name),
                              getattr(material_module, name))


class TestElasticConstantConversions(EngineeringMaterialCase):
    def test_round_trip_all_three_factories(self):
        for nu in (-0.5, -0.2, 0.0, 0.3, 0.45):
            with self.subTest(poisson=nu):
                initial = catory.material_from_young_poisson(
                    name="roundtrip", young_Pa=210e9, poisson=nu)
                self.check_elastic_constants(initial)
                if nu == 0.0:
                    self.assertEqual(initial.lame_lambda_Pa, 0.0)
                elif nu < 0.0:
                    self.assertLess(initial.lame_lambda_Pa, 0.0)
                else:
                    self.assertGreater(initial.lame_lambda_Pa, 0.0)

                from_lame = catory.material_from_lame(
                    name="roundtrip",
                    lame_lambda_Pa=initial.lame_lambda_Pa,
                    shear_modulus_Pa=initial.shear_modulus_Pa)
                self.check_elastic_constants(from_lame)
                self.assertEqual(from_lame.young_Pa, initial.young_Pa)
                self.assertRelative(from_lame.young_Pa, initial.young_Pa)
                self.assertRelative(from_lame.poisson, initial.poisson)
                self.assertEqual(
                    from_lame.lame_lambda_Pa, initial.lame_lambda_Pa)
                self.assertEqual(
                    from_lame.shear_modulus_Pa, initial.shear_modulus_Pa)

                from_bulk = catory.material_from_bulk_shear(
                    name="roundtrip",
                    bulk_modulus_Pa=from_lame.bulk_modulus_Pa,
                    shear_modulus_Pa=from_lame.shear_modulus_Pa)
                self.check_elastic_constants(from_bulk)
                self.assertRelative(from_bulk.young_Pa, initial.young_Pa)
                self.assertRelative(from_bulk.poisson, initial.poisson)
                self.assertLessEqual(
                    _relative_error(from_bulk.young_Pa, initial.young_Pa),
                    1e-14)
                self.assertLessEqual(
                    _relative_error(from_bulk.poisson, initial.poisson),
                    1e-14)

                direct_bulk = catory.material_from_bulk_shear(
                    name="roundtrip",
                    bulk_modulus_Pa=initial.bulk_modulus_Pa,
                    shear_modulus_Pa=initial.shear_modulus_Pa)
                self.assertRelative(direct_bulk.young_Pa, initial.young_Pa)
                self.assertRelative(direct_bulk.poisson, initial.poisson)

    def test_defaults_and_zero_expansion(self):
        material = catory.material_from_young_poisson(
            young_Pa=200e9, poisson=0.25)
        self.assertEqual(material.name, "custom")
        self.assertEqual(material.density_kg_m3, 7850.0)
        self.assertEqual(material.conductivity_W_mK, 50.0)
        self.assertEqual(material.specific_heat_J_kgK, 460.0)
        self.assertEqual(material.thermal_expansion_1_K, 12e-6)
        self.assertIsNone(material.yield_stress_Pa)

        zero_expansion = catory.material_from_young_poisson(
            young_Pa=200e9, poisson=0.25, thermal_expansion_1_K=0.0)
        self.assertEqual(zero_expansion.thermal_expansion_1_K, 0.0)
        self.assertEqual(
            zero_expansion.to_dict()["thermal_expansion_1_K"], 0.0)

    def test_bulk_shear_conversion_matches_formula(self):
        # Cu-like K/G yields a positive nu and lambda.
        material = catory.material_from_bulk_shear(
            bulk_modulus_Pa=140e9, shear_modulus_Pa=48e9)
        self.check_elastic_constants(material)
        self.assertLessEqual(
            _relative_error(
                material.poisson,
                (3 * 140e9 - 2 * 48e9) / (2 * (3 * 140e9 + 48e9))),
            1e-14)


class TestMaterialIntegrations(EngineeringMaterialCase):
    def test_steel_s355_matches_section_in_frame_3d(self):
        steel = catory.STEEL_S355
        section = catory.i_beam_section(
            height_m=0.20, flange_width_m=0.10,
            web_thickness_m=0.008, flange_thickness_m=0.012)
        length = 2.0
        member = catory.FrameMember3D(
            0, 1, steel.young_Pa, steel.shear_modulus_Pa,
            section.area_m2, section.iy_m4, section.iz_m4,
            section.j_torsion_m4)
        fixed = {(0, axis): 0.0 for axis in range(6)}
        axial = catory.solve_frame_3d(
            [(0.0, 0.0, 0.0), (length, 0.0, 0.0)], [member],
            fixed_dofs=fixed, nodal_forces={(1, "x"): 1000.0})
        self.assertLessEqual(axial.relative_residual, 1e-10)
        self.assertRelative(
            axial.displacements[1][0],
            1000.0 * length / (steel.young_Pa * section.area_m2),
            tolerance=1e-11)
        torsion = catory.solve_frame_3d(
            [(0.0, 0.0, 0.0), (length, 0.0, 0.0)], [member],
            fixed_dofs=fixed, nodal_forces={(1, "rx"): 1000.0})
        self.assertLessEqual(torsion.relative_residual, 1e-10)
        self.assertRelative(
            torsion.displacements[1][3],
            1000.0 * length / (
                steel.shear_modulus_Pa * section.j_torsion_m4),
            tolerance=1e-11)

    def test_concrete_c30_37_conductivity_in_thermal_q4(self):
        concrete = catory.CONCRETE_C30_37
        length = 2.0
        mesh = catory.rectangle_q4(length, 1.0, 8, 1)
        fixed = {}
        for node, (x, _y) in enumerate(mesh.points):
            if abs(x) < 1e-12:
                fixed[node] = 0.0
            elif abs(x - length) < 1e-12:
                fixed[node] = 100.0
        result = catory.solve_thermal_q4(
            mesh, conductivity_W_mK=concrete.conductivity_W_mK,
            thickness_m=0.1, fixed_temperatures=fixed)
        self.assertLessEqual(result.relative_residual, 1e-10)
        for node, (x, _y) in enumerate(mesh.points):
            self.assertTrue(math.isclose(
                result.temperatures_K[node], 50.0 * x,
                rel_tol=0.0, abs_tol=1e-9), (node, x))
        expected_qx = -concrete.conductivity_W_mK * 50.0
        for qx, qy in result.element_fluxes_W_m2:
            self.assertTrue(math.isclose(
                qx, expected_qx, rel_tol=1e-12, abs_tol=1e-12))
            self.assertLessEqual(abs(qy), 1e-12)


class TestMaterialValidationHardening(EngineeringMaterialCase):
    def test_extreme_scales_overflow_and_underflow_refused(self):
        cases = (
            lambda: catory.material_from_young_poisson(
                young_Pa=1e308, poisson=0.3),
            lambda: catory.material_from_young_poisson(
                young_Pa=1e308, poisson=0.49),
            lambda: catory.material_from_young_poisson(
                young_Pa=1e-308, poisson=0.3),
            lambda: catory.material_from_young_poisson(
                young_Pa=sys.float_info.min, poisson=-0.9),
            lambda: catory.material_from_young_poisson(
                young_Pa=1e-300, poisson=1e-20),
            lambda: catory.material_from_young_poisson(
                young_Pa=1e307, poisson=0.5 - 1e-9),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=1e308, shear_modulus_Pa=1e308),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=1e308, shear_modulus_Pa=1e308),
        )
        for index, call in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(catory.ModelError):
                    call()

    def test_nonzero_decimal_underflow_and_negative_refusals(self):
        cases = (
            lambda: catory.material_from_young_poisson(
                young_Pa=1e100, poisson=Decimal("1e-350")),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=Decimal("-1e-9999"),
                shear_modulus_Pa=1e9),
            lambda: catory.material_from_young_poisson(
                young_Pa=210e9, poisson=0.3,
                thermal_expansion_1_K=Decimal("-1e-9999")),
            lambda: catory.material_from_young_poisson(
                young_Pa=210e9, poisson=Decimal("NaN")),
        )
        for index, call in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(catory.ModelError):
                    call()

        zero_poisson_int = catory.material_from_young_poisson(
            young_Pa=210e9, poisson=0)
        zero_poisson_decimal = catory.material_from_young_poisson(
            young_Pa=210e9, poisson=Decimal("0"))
        for material in (zero_poisson_int, zero_poisson_decimal):
            self.assertEqual(material.poisson, 0.0)
            self.assertEqual(material.lame_lambda_Pa, 0.0)
        zero_lame = catory.material_from_lame(
            lame_lambda_Pa=Decimal("0"), shear_modulus_Pa=1e9)
        self.assertEqual(zero_lame.lame_lambda_Pa, 0.0)
        zero_expansion = catory.material_from_young_poisson(
            young_Pa=210e9, poisson=0.3,
            thermal_expansion_1_K=Decimal("0"))
        self.assertEqual(zero_expansion.thermal_expansion_1_K, 0.0)

    def test_poisson_boundaries_and_refusals(self):
        for nu in (-1.0, 0.5, -1.0 + 1e-12, 0.5 - 1e-12,
                   -1.000001, 0.500001, math.nan, math.inf, -math.inf):
            with self.subTest(poisson=repr(nu)):
                with self.assertRaises(catory.ModelError):
                    catory.material_from_young_poisson(
                        young_Pa=200e9, poisson=nu)
        for nu in (-1.0 + 1e-9 + 1e-12, 0.5 - 1e-9 - 1e-12):
            with self.subTest(admissible=repr(nu)):
                material = catory.material_from_young_poisson(
                    young_Pa=200e9, poisson=nu)
                self.check_elastic_constants(material)

    def test_invalid_lame_and_bulk_shear_refusals(self):
        bad_lame = (
            lambda: catory.material_from_lame(
                lame_lambda_Pa=1e9, shear_modulus_Pa=0.0),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=1e9, shear_modulus_Pa=-1.0),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=-1e9, shear_modulus_Pa=1e9),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=-0.7e9, shear_modulus_Pa=1e9),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=1e10, shear_modulus_Pa=1.0),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=-2.0 / 3.0 + 1e-10,
                shear_modulus_Pa=1.0),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=True, shear_modulus_Pa=1e9),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=1e9, shear_modulus_Pa=True),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=math.nan, shear_modulus_Pa=1e9),
            lambda: catory.material_from_lame(
                lame_lambda_Pa=1e9, shear_modulus_Pa=math.inf),
        )
        for index, call in enumerate(bad_lame):
            with self.subTest(case=index):
                with self.assertRaises(catory.ModelError):
                    call()
        bad_bulk = (
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=0.0, shear_modulus_Pa=1e9),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=1e9, shear_modulus_Pa=0.0),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=-1e9, shear_modulus_Pa=1e9),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=1e9, shear_modulus_Pa=-1e9),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=1e9, shear_modulus_Pa=1.0),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=1e-10, shear_modulus_Pa=1.0),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=True, shear_modulus_Pa=1e9),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=1e9, shear_modulus_Pa=False),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=math.nan, shear_modulus_Pa=1e9),
            lambda: catory.material_from_bulk_shear(
                bulk_modulus_Pa=1e9, shear_modulus_Pa=math.inf),
        )
        for index, call in enumerate(bad_bulk):
            with self.subTest(case=index):
                with self.assertRaises(catory.ModelError):
                    call()

    def test_bool_nan_inf_and_field_refusals(self):
        bad_scalars = (True, False, math.nan, math.inf, -math.inf,
                       "1.0", None, 1 + 2j)
        fields = (
            "young_Pa", "poisson", "density_kg_m3",
            "conductivity_W_mK", "specific_heat_J_kgK",
            "thermal_expansion_1_K", "yield_stress_Pa",
        )
        for field in fields:
            for value in bad_scalars:
                if field == "yield_stress_Pa" and value is None:
                    continue
                with self.subTest(field=field, value=repr(value)):
                    kwargs = {"young_Pa": 200e9, "poisson": 0.3}
                    kwargs[field] = value
                    with self.assertRaises(catory.ModelError):
                        catory.material_from_young_poisson(**kwargs)
        for field, value in (
                ("density_kg_m3", 0.0), ("conductivity_W_mK", -1.0),
                ("specific_heat_J_kgK", 0.0),
                ("thermal_expansion_1_K", -1e-6),
                ("yield_stress_Pa", 0.0),
                ("yield_stress_Pa", -1.0),
                ("young_Pa", 0.0), ("young_Pa", -1.0)):
            with self.subTest(field=field, value=value):
                kwargs = {"young_Pa": 200e9, "poisson": 0.3}
                kwargs[field] = value
                with self.assertRaises(catory.ModelError):
                    catory.material_from_young_poisson(**kwargs)

    def test_name_validation_and_printable_unicode(self):
        bad_names = (
            "", "a" * 129, "bad\nname", "bad\tname", "bad\x00name",
            "\x1b[31mred", "zero\u200bwidth", 123, None, True, b"steel",
        )
        for name in bad_names:
            with self.subTest(name=repr(name)):
                with self.assertRaises(catory.ModelError):
                    catory.material_from_young_poisson(
                        name=name, young_Pa=200e9, poisson=0.3)
        accepted = (
            "a" * 128,
            "Acier §355 é",
        )
        for name in accepted:
            with self.subTest(name=name):
                material = catory.material_from_young_poisson(
                    name=name, young_Pa=200e9, poisson=0.3)
                self.assertEqual(material.name, name)
                json.dumps(material.to_dict(), allow_nan=False)

    def test_direct_construction_and_tampered_to_dict_refusals(self):
        good = catory.STEEL_S355.to_dict()
        rebuilt = catory.EngineeringMaterial(**good)
        self.assertEqual(rebuilt, catory.STEEL_S355)
        inconsistent = (
            ("shear_modulus_Pa", good["shear_modulus_Pa"] * 1.01),
            ("bulk_modulus_Pa", good["bulk_modulus_Pa"] * 1.01),
            ("lame_lambda_Pa", good["lame_lambda_Pa"] * 1.01),
            ("young_Pa", math.nan),
            ("poisson", 0.5),
            ("density_kg_m3", 1e-320),
            ("name", "bad\nname"),
        )
        for field, value in inconsistent:
            with self.subTest(field=field):
                with self.assertRaises(catory.ModelError):
                    catory.EngineeringMaterial(**{**good, field: value})

        tampered_cases = (
            ("name", "bad\x01name"),
            ("name", 123),
            ("young_Pa", math.nan),
            ("young_Pa", math.inf),
            ("poisson", 0.0 - 1e-12),
            ("shear_modulus_Pa", True),
            ("bulk_modulus_Pa", math.inf),
            ("lame_lambda_Pa", 1),
            ("density_kg_m3", 1e-320),
            ("conductivity_W_mK", -1.0),
            ("specific_heat_J_kgK", math.nan),
            ("thermal_expansion_1_K", -1e-6),
            ("yield_stress_Pa", 0),
            ("yield_stress_Pa", math.nan),
        )
        for field, value in tampered_cases:
            with self.subTest(field=field, value=repr(value)):
                material = catory.material_from_young_poisson(
                    young_Pa=200e9, poisson=0.3)
                object.__setattr__(material, field, value)
                with self.assertRaises(catory.ModelError):
                    material.to_dict()
        material = catory.material_from_young_poisson(
            young_Pa=200e9, poisson=0.3)
        object.__setattr__(
            material, "shear_modulus_Pa",
            material.shear_modulus_Pa * 1.01)
        with self.assertRaises(catory.ModelError):
            material.to_dict()

    def test_frozen_immutability_and_hashing(self):
        material = catory.STEEL_S355
        self.assertTrue(dataclasses.is_dataclass(material))
        for field, value in (
                ("name", "other"), ("young_Pa", 1.0),
                ("poisson", 0.25), ("density_kg_m3", 1.0),
                ("yield_stress_Pa", None)):
            with self.subTest(field=field):
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(material, field, value)
        clone = catory.material_from_young_poisson(
            name=material.name,
            young_Pa=material.young_Pa,
            poisson=material.poisson,
            density_kg_m3=material.density_kg_m3,
            conductivity_W_mK=material.conductivity_W_mK,
            specific_heat_J_kgK=material.specific_heat_J_kgK,
            thermal_expansion_1_K=material.thermal_expansion_1_K,
            yield_stress_Pa=material.yield_stress_Pa)
        self.assertEqual(clone, material)
        self.assertEqual(hash(clone), hash(material))


if __name__ == "__main__":
    unittest.main()
