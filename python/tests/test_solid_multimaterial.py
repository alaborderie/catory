"""Tests of per-element materials in SolidModel (3D T4 ``material_element``).

Standard library only. Covers:
- Python API: assign_material with CellGroup and Material, text emission,
  idempotence, conflicts, atomic refusals, incompatibilities with
  plastic/hyperelastic/friction, and material alpha emission on
  thermal_expansion (real per-cell expansion_element lines).
- Real ``solid`` solver, PCG and ``--direct``: bimatériau traction 3D T4
  against the exact free-uniaxial-stress solution (same nu/E in both layers).
- End-to-end ``ThermalModel`` 3D -> ``SolidModel.thermal_expansion`` on a
  thermoelastic bilayer with two materials (E, nu, alpha), exact plane-strain
  solution, force/moment equilibrium and PCG/direct agreement.
"""

import math
import os
import sys
import unittest
from fractions import Fraction as Q
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
ROOT = PACKAGE.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import results as result_module  # noqa: E402

SOLID_BINARY = Path(os.environ.get("SOLID_BINARY", ROOT / "solid" / "build" / "solid"))
THERMAL_BINARY = Path(os.environ.get("THERMAL_BINARY", ROOT / "thermal" / "build" / "thermal"))
REL = 1e-7


def uniform_thermal_result(mesh, temperature, unit="degC"):
    """Result of a uniform 3D thermal field (real binary when available)."""
    thermal = catory.ThermalModel(mesh, 10.0, temperature_unit=unit)
    thermal.temperature_many({i: temperature for i in range(len(mesh.points))})
    if THERMAL_BINARY.is_file():
        result = thermal.solve(binary=THERMAL_BINARY)
        for value in result.temperature:
            if abs(value - temperature) > 1e-9:
                raise AssertionError("uniform thermal field expected")
        return result
    return result_module.ThermalResult(
        mesh=mesh, temperature=[float(temperature)] * len(mesh.points),
        reaction=[0.0] * len(mesh.points),
        flux=[(0.0, 0.0, 0.0)] * len(mesh.cells),
        temperature_unit=unit, iterations=0, residual=0.0, energy={},
        method="cg", factor_bytes=0)


def layer_groups(mesh, axis, split):
    first, second = [], []
    for cell, nodes in enumerate(mesh.cells):
        coordinate = sum(mesh.points[n][axis] for n in nodes) / len(nodes)
        (first if coordinate < split else second).append(cell)
    return mesh.cell_group(first), mesh.cell_group(second)


def face_area(points, face):
    a, b, c = (points[n] for n in face)
    u = [b[k] - a[k] for k in range(3)]
    v = [c[k] - a[k] for k in range(3)]
    cross = [u[1] * v[2] - u[2] * v[1],
             u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0]]
    return 0.5 * math.sqrt(sum(value * value for value in cross))


def lambdas(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


class SolidMaterialsApi(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.box(2.0, 1.0, 1.0, 2, 1, 1)
        self.left, self.right = layer_groups(self.mesh, 0, 1.0)
        self.other_mesh = catory.box(2.0, 1.0, 1.0, 1, 1, 1)
        self.other_group = self.other_mesh.cell_group([0])

    def model(self, **options):
        return catory.SolidModel(self.mesh, 210e9, 0.30, **options)

    def rejected(self, model, action):
        before = model.to_text()
        with self.assertRaises(catory.ModelError):
            action()
        self.assertEqual(model.to_text(), before)

    def test_assign_material_text_and_atomicity(self):
        model = self.model()
        right_material = catory.Material(young=70e9, poisson=0.10)
        model.assign_material(self.right, right_material)
        text = model.to_text()
        self.assertIn("material 210000000000.0 0.3\n", text)
        lines = [line for line in text.splitlines()
                 if line.startswith("material_element ")]
        expected = [f"material_element {cell + 1} 70000000000.0 0.1"
                    for cell in sorted(self.right)]
        self.assertEqual(lines, expected)
        self.assertEqual(len({int(line.split()[1]) for line in lines}),
                         len(self.right))

        # Repeating the same material is idempotent and emits no duplicate line.
        model.assign_material(self.right, catory.Material(young=70e9, poisson=0.10))
        self.assertEqual(model.to_text(), text)

        conflict = self.mesh.cell_group([sorted(self.right)[0],
                                         sorted(self.left)[0]])
        for action in (
                lambda: model.assign_material(self.right,
                                              catory.Material(young=90e9, poisson=0.1)),
                lambda: model.assign_material(conflict,
                                              catory.Material(young=90e9, poisson=0.1)),
                lambda: model.assign_material(self.other_group, right_material),
                lambda: model.assign_material([0], right_material),
                lambda: model.assign_material(self.right,
                                              catory.Material(conductivity=5.0)),
                lambda: model.assign_material(self.right, {"young": 1.0, "poisson": 0.1}),
        ):
            with self.subTest(action=action):
                self.rejected(model, action)

    def test_incompatible_options_are_atomic_in_both_directions(self):
        material = catory.Material(young=70e9, poisson=0.10)
        incompatible = (
            ("plastic", self.model(plastic=(250e6, 1e9))),
            ("hyperelastic", self.model(hyperelastic=True)),
            ("friction", self.model(frictions={0: (0.0, 0.2)})),
        )
        for word, target in incompatible:
            with self.subTest(direction="assign_material", word=word):
                before = target.to_text()
                with self.assertRaises(catory.ModelError) as caught:
                    target.assign_material(self.right, material)
                self.assertIn(word, str(caught.exception))
                self.assertEqual(target.to_text(), before)

        assigned = self.model()
        assigned.assign_material(self.right, material)
        before = assigned.to_text()
        for action, word in (
                (lambda: setattr(assigned, "hyperelastic", True), "hyperelastic"),
                (lambda: setattr(assigned, "plastic", (250e6, 1e9)), "plastic"),
                (lambda: assigned.plastic_element(0, (250e6, 1e9)), "plastic"),
                (lambda: assigned.assign_plastic(self.right, (250e6, 1e9)), "plastic"),
                (lambda: assigned.friction(0, 0.0, 0.2), "friction"),
        ):
            with self.subTest(action=word):
                with self.assertRaises(catory.ModelError) as caught:
                    action()
                self.assertIn(word, str(caught.exception))
                self.assertEqual(assigned.to_text(), before)

    def test_thermal_expansion_material_alphas(self):
        mesh = catory.box(0.4, 0.2, 0.2, 2, 1, 2)
        lower, upper = layer_groups(mesh, 2, 0.1)
        steel = catory.Material(conductivity=10.0, young=210e9, poisson=0.30, alpha=12e-6)
        insulation = catory.Material(conductivity=30.0, young=70e9, poisson=0.33, alpha=24e-6)
        thermal = uniform_thermal_result(mesh, 70.0)
        model = catory.SolidModel(mesh, 210e9, 0.30)
        model.assign_material(lower, steel)
        model.assign_material(upper, insulation)
        before = model.to_text()
        self.assertNotIn("expansion", before)

        # Scalar alpha is the global fallback; material alpha emits overrides.
        model.thermal_expansion(thermal, alpha=5e-6, reference=20.0, unit="degC")
        text = model.to_text()
        self.assertIn("expansion 5e-06 20.0\n", text)
        expected = {}
        for cell in range(len(mesh.cells)):
            material = steel if cell in set(lower) else insulation
            expected[cell] = material.alpha
        expansion = {int(line.split()[1]) - 1: float(line.split()[2])
                     for line in text.splitlines()
                     if line.startswith("expansion_element ")}
        self.assertEqual(expansion, expected)
        self.assertEqual(model.expansion_elements, expected)
        material_lines = [line for line in text.splitlines()
                          if line.startswith("material_element ")]
        self.assertEqual(len(material_lines), len(mesh.cells))

        # Explicit per-cell override has precedence over material alpha.
        model.thermal_expansion(thermal, alpha=5e-6, reference=20.0, unit="degC",
                                element_alpha={0: 9e-6})
        expansion = {int(line.split()[1]) - 1: float(line.split()[2])
                     for line in model.to_text().splitlines()
                     if line.startswith("expansion_element ")}
        expected[0] = 9e-6
        self.assertEqual(expansion, expected)

        # alpha omitted: every cell needs a material with alpha.
        full = catory.SolidModel(mesh, 210e9, 0.30)
        full.assign_material(lower, steel)
        full.assign_material(upper, insulation)
        full.thermal_expansion(thermal, reference=20.0, unit="degC")
        full_text = full.to_text()
        self.assertIn("expansion 1.2e-05 20.0\n", full_text)
        expansion = {int(line.split()[1]) - 1: float(line.split()[2])
                     for line in full_text.splitlines()
                     if line.startswith("expansion_element ")}
        self.assertEqual(expansion, {cell: (steel if cell in set(lower) else insulation).alpha
                                     for cell in range(len(mesh.cells))})

        # A material without alpha leaves a cell uncovered when alpha is omitted.
        no_alpha = catory.Material(conductivity=5.0, young=100e9, poisson=0.25)
        partial = catory.SolidModel(mesh, 210e9, 0.30)
        partial.assign_material(lower, steel)
        partial.assign_material(upper, no_alpha)
        before = partial.to_text()
        with self.assertRaisesRegex(catory.ModelError, "every cell"):
            partial.thermal_expansion(thermal, reference=20.0, unit="degC")
        self.assertEqual(partial.to_text(), before)
        partial.thermal_expansion(thermal, alpha=5e-6, reference=20.0, unit="degC")
        expansion = {int(line.split()[1]) - 1: float(line.split()[2])
                     for line in partial.to_text().splitlines()
                     if line.startswith("expansion_element ")}
        self.assertEqual(expansion, {cell: steel.alpha for cell in sorted(lower)})


class SolidMaterialsSolvers(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SOLID_BINARY.is_file(), f"missing built binary: {SOLID_BINARY}")

    def test_bimaterial_tension_3d_pcg_and_direct(self):
        mesh = catory.box(2.0, 1.0, 1.0, 4, 1, 1)
        right_cells, _ = layer_groups(mesh, 0, 1.0)
        right = mesh.cell_group([i for i in range(len(mesh.cells))
                                 if i not in set(right_cells)])
        E1, NU1, E2, NU2 = 210e9, 0.30, 70e9, 0.10
        sigma = 100e6
        model = catory.SolidModel(mesh, E1, NU1)
        model.assign_material(right, catory.Material(young=E2, poisson=NU2))
        text = model.to_text()
        self.assertIn(f"material_element {sorted(right)[0] + 1} 70000000000.0 0.1",
                      text)
        model.fix("xmin", ux=0.0)
        points = mesh.points
        def nid(x, y, z):
            return next(i for i, p in enumerate(points)
                        if abs(p[0] - x) < 1e-12 and abs(p[1] - y) < 1e-12
                        and abs(p[2] - z) < 1e-12)
        model.fix(nid(0.0, 0.0, 0.0), uy=0.0, uz=0.0)
        model.fix(nid(0.0, 1.0, 0.0), uz=0.0)
        for facet in mesh.group("xmax"):
            area = face_area(points, facet)
            for node in facet:
                model.force(node, fx=sigma * area / 3.0)
        outputs = {}
        for direct in (False, True):
            with self.subTest(direct=direct):
                result = model.solve(binary=SOLID_BINARY, direct=direct)
                self.assertEqual(result.method, "ldlt" if direct else "cg")
                for node, (x, y, z) in enumerate(points):
                    if x <= 1.0:
                        ux = sigma * x / E1
                    else:
                        ux = sigma * (1.0 / E1 + (x - 1.0) / E2)
                    lateral = NU1 / E1 * sigma
                    self.assertAlmostEqual(result.displacement[node][0], ux,
                                           delta=abs(ux) * 1e-8 + 1e-12)
                    self.assertAlmostEqual(result.displacement[node][1],
                                           -lateral * y,
                                           delta=abs(lateral * y) * 1e-8 + 1e-12)
                    self.assertAlmostEqual(result.displacement[node][2],
                                           -lateral * z,
                                           delta=abs(lateral * z) * 1e-8 + 1e-12)
                for stress, vm in zip(result.stress, result.von_mises):
                    self.assertAlmostEqual(stress[0], sigma, delta=sigma * 1e-7)
                    for value in stress[1:]:
                        self.assertAlmostEqual(value, 0.0, delta=sigma * 1e-7)
                    self.assertAlmostEqual(vm, sigma, delta=sigma * 1e-7)
                for key in ("sum_fx_N", "sum_fy_N", "sum_fz_N"):
                    self.assertLessEqual(abs(result.equilibrium[key]),
                                         1e-6 * sigma, result.equilibrium)
                for key in ("sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
                    self.assertLessEqual(abs(result.equilibrium[key]),
                                         1e-6 * sigma * 2.0, result.equilibrium)
                outputs[direct] = result
        for node in range(len(points)):
            for axis in range(3):
                self.assertAlmostEqual(
                    outputs[False].displacement[node][axis],
                    outputs[True].displacement[node][axis],
                    delta=max(abs(outputs[False].displacement[node][axis]), 1.0) * 1e-7)

    def test_bilayer_thermoelastic_3d_end_to_end(self):
        mesh = catory.box(0.2, 0.1, 0.2, 2, 1, 4)
        lower, upper = layer_groups(mesh, 2, 0.1)
        steel = catory.Material(conductivity=10.0, young=210e9, poisson=0.30, alpha=12e-6)
        alloy = catory.Material(conductivity=30.0, young=70e9, poisson=0.33, alpha=24e-6)
        # Build the 3D thermal model on the same ordered mesh and share the
        # same Material objects with the mechanical model.
        thermal = catory.ThermalModel(mesh, steel.conductivity, temperature_unit="degC")
        thermal.assign_material(lower, steel)
        thermal.assign_material(upper, alloy)
        thermal.temperature_many({i: 70.0 for i in range(len(mesh.points))})
        if THERMAL_BINARY.is_file():
            field = thermal.solve(binary=THERMAL_BINARY)
            for value in field.temperature:
                self.assertAlmostEqual(value, 70.0, delta=1e-9)
        else:
            field = result_module.ThermalResult(
                mesh=mesh, temperature=[70.0] * len(mesh.points),
                reaction=[0.0] * len(mesh.points),
                flux=[(0.0, 0.0, 0.0)] * len(mesh.cells),
                temperature_unit="degC", iterations=0, residual=0.0,
                energy={}, method="cg", factor_bytes=0)

        model = catory.SolidModel(mesh, steel.young, steel.poisson)
        model.assign_material(lower, steel)
        model.assign_material(upper, alloy)
        model.thermal_expansion(field, reference=20.0, unit="degC")
        text = model.to_text()
        self.assertEqual(len([l for l in text.splitlines()
                              if l.startswith("material_element ")]),
                         len(mesh.cells))
        expansion = {int(line.split()[1]) - 1: float(line.split()[2])
                     for line in text.splitlines()
                     if line.startswith("expansion_element ")}
        self.assertEqual(expansion, {cell: (steel if cell in set(lower) else alloy).alpha
                                     for cell in range(len(mesh.cells))})

        # Exact plane-strain bilayer reference: uy = uz = 0, common axial
        # strain enforcing zero axial resultant under uniform deltaT = 50 K.
        data = ((steel, Q(1, 10)), (alloy, Q(1, 10)))
        props = []
        for material, h in data:
            E = Q(str(material.young))
            nu = Q(str(material.poisson))
            alpha = Q(str(material.alpha))
            lam, mu = lambdas(E, nu)
            props.append((E, nu, alpha, h, lam, mu,
                          E * alpha * Q(50) / (1 - 2 * nu)))
        eps0 = (sum(h * thermal for _, _, _, h, _, _, thermal in props)
                / sum(h * (lam + 2 * mu)
                      for _, _, _, h, lam, mu, _ in props))
        stresses = []
        for E, nu, alpha, h, lam, mu, thermal in props:
            sxx = (lam + 2 * mu) * eps0 - thermal
            syy = lam * eps0 - thermal
            szz = syy
            vm = math.sqrt(float(((sxx - syy) ** 2 + (syy - szz) ** 2
                                  + (szz - sxx) ** 2) / 2))
            stresses.append((float(sxx), float(syy), float(szz), vm))

        model.fix(range(len(mesh.points)), uy=0.0, uz=0.0)
        model.fix("xmin", ux=0.0)
        model.fix("xmax", ux=float(eps0 * Q("0.2")))
        lower_set = set(lower)
        outputs = {}
        for direct in (False, True):
            with self.subTest(direct=direct):
                result = model.solve(binary=SOLID_BINARY, direct=direct)
                self.assertEqual(result.method, "ldlt" if direct else "cg")
                for node, (x, y, z) in enumerate(mesh.points):
                    self.assertAlmostEqual(result.displacement[node][0],
                                           float(eps0) * x,
                                           delta=max(abs(float(eps0) * x), 1e-12) * 1e-8)
                    self.assertEqual(result.displacement[node][1], 0.0)
                    self.assertEqual(result.displacement[node][2], 0.0)
                for cell, (stress, vm) in enumerate(zip(result.stress,
                                                        result.von_mises)):
                    sxx, syy, szz, exact_vm = stresses[0 if cell in lower_set else 1]
                    self.assertAlmostEqual(stress[0], sxx, delta=abs(sxx) * 1e-7)
                    self.assertAlmostEqual(stress[1], syy, delta=abs(syy) * 1e-7)
                    self.assertAlmostEqual(stress[2], szz, delta=abs(szz) * 1e-7)
                    for value in stress[3:]:
                        self.assertAlmostEqual(value, 0.0, delta=abs(sxx) * 1e-7)
                    self.assertAlmostEqual(vm, exact_vm,
                                           delta=max(abs(exact_vm), 1.0) * 1e-7)
                force_scale = max(abs(p[0]) for p in stresses) * 0.2 * 0.1
                for key in ("sum_fx_N", "sum_fy_N", "sum_fz_N"):
                    self.assertLessEqual(abs(result.equilibrium[key]),
                                         1e-6 * force_scale, result.equilibrium)
                for key in ("sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
                    self.assertLessEqual(abs(result.equilibrium[key]),
                                         1e-6 * force_scale * 0.4, result.equilibrium)
                outputs[direct] = result
        for node in range(len(mesh.points)):
            for axis in range(3):
                self.assertAlmostEqual(
                    outputs[False].displacement[node][axis],
                    outputs[True].displacement[node][axis],
                    delta=max(abs(outputs[False].displacement[node][axis]), 1e-12) * 1e-7)


if __name__ == "__main__":
    unittest.main()
