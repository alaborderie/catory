"""Robin boundary conditions. Only RealBinaryRobin invokes the thermal solver."""

import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402
from catory.results import read_thermal  # noqa: E402


def triangle():
    return catory.Mesh([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                       {"edge": [(0, 1)], "reverse": [(1, 0)]})


def tetrahedron():
    return catory.Mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                       [(0, 1, 2, 3)], {"face": [(0, 2, 1)]})


class SerializationAndValidation(unittest.TestCase):
    def test_overlapping_films_and_other_conditions(self):
        mesh = triangle()
        mesh.boundaries["both"] = [(1, 0), (1, 2)]
        model = catory.ThermalModel(mesh, 2, thickness=0.25, temperature_unit="degC")
        model.temperature("edge", 5)
        model.flux("edge", 8)
        model.convection("edge", 2.5, -12)
        model.convection("edge", 2.5, -12)
        model.convection("both", 4, 0)
        lines = model.to_text().splitlines()
        self.assertIn("temperature 1 5.0", lines)
        self.assertIn("temperature 2 5.0", lines)
        self.assertIn("flux 1 2 8.0", lines)
        films = [line for line in lines if line.startswith("convection ")]
        self.assertEqual(films, ["convection 1 2 2.5 -12.0"] * 2 + [
            "convection 2 1 4.0 0.0", "convection 2 3 4.0 0.0"])
        self.assertLess(lines.index("dimension 2"), lines.index(films[0]))
        self.assertEqual(model._convection_facets, {(0, 1), (1, 2)})

    def test_face_and_temperature_units(self):
        texts = []
        for unit in ("degC", "K"):
            model = catory.ThermalModel(tetrahedron(), 3, temperature_unit=unit)
            model.convection("face", 10, 20.25)
            texts.append(model.to_text())
            lines = texts[-1].splitlines()
            self.assertLess(lines.index("dimension 3"),
                            lines.index("convection 1 3 2 10.0 20.25"))
            self.assertEqual(model._convection_facets, {(0, 1, 2)})
        self.assertEqual(*texts)
        mesh3 = tetrahedron()
        mesh3.boundaries["permuted"] = [(2, 1, 0), (0, 1, 3)]
        overlap = catory.ThermalModel(mesh3, 3)
        overlap.convection("face", 10, 20)
        overlap.convection("permuted", 5, 30)
        self.assertEqual(overlap._convection_facets, {(0, 1, 2), (0, 1, 3)})

    def test_atomic_rejection(self):
        mesh = catory.Mesh([(0, 0), (1, 0), (1, 1), (0, 1)],
                           [(0, 1, 2), (0, 2, 3)], {
                               "edge": [(0, 1)], "empty": [], "inside": [(0, 2)],
                               "mixed": [(1, 2), (2, 3), (0, 2)]})
        # Inject invalid boundary entries after Mesh.__init__ validation so
        # ThermalModel.convection's own defensive facet checks remain exercised.
        mesh.boundaries["absent"] = [(1, 3)]
        mesh.boundaries["duplicate"] = [(1, 1)]
        model = catory.ThermalModel(mesh, 2, thickness=1)
        model.convection("edge", 3, 10)
        before = model.to_text()
        facets = model._convection_facets.copy()
        bad_groups = ("missing", 1, ["edge"], "empty", "inside", "absent", "duplicate", "mixed")
        invalid = [(group, 1, 0) for group in bad_groups]
        bad_numbers = (float("nan"), float("inf"), -float("inf"), True, False, "1",
                       1e-310, -1e-310)
        invalid.extend(("edge", h, 0) for h in (0, -0.0, -5, *bad_numbers))
        invalid.extend(("edge", 1, ambient) for ambient in bad_numbers)
        for args in invalid:
            with self.subTest(args=args):
                with self.assertRaises(catory.ModelError):
                    model.convection(*args)
                self.assertEqual(model.to_text(), before)
                self.assertEqual(model._convection_facets, facets)


ENERGY = "# energy source_W 0 boundary_flux_W 3 reaction_W -3 imbalance_W 0"
FILM = "# convection heat_W -2 neumann_flux_W 5 facets 1"


def output(*metadata):
    return "\n".join(("# catory thermal: T3",
                      "# solver cg jacobi iterations 1 relative_residual 0",
                      *metadata, "node 1 0 0 12 -3", "node 2 1 0 12 0",
                      "node 3 0 1 12 0", "element 1 0 0", ""))


class ResultParsing(unittest.TestCase):
    def test_optional_diagnostic(self):
        for lines in ((ENERGY,), (ENERGY, FILM)):
            result = read_thermal(triangle(), output(*lines), "K")
            self.assertEqual(set(result.energy), {
                "source_W", "boundary_flux_W", "reaction_W", "imbalance_W"})
            if len(lines) == 1:
                self.assertIsNone(result.convection)
            else:
                self.assertEqual(result.convection, catory.ConvectionResult(-2, 5, 1))
                with self.assertRaises(FrozenInstanceError):
                    result.convection.facets = 2

    def test_display_rounding_and_cancellation(self):
        energy = "# energy source_W 1e20 boundary_flux_W 1 reaction_W -1e20 imbalance_W 1"
        film = "# convection heat_W -1e20 neumann_flux_W 1e20 facets 1"
        result = read_thermal(triangle(), output(energy, film), "K")
        self.assertEqual(result.energy["imbalance_W"], 1)
        self.assertEqual(result.convection.heat_W, -1e20)
        rounded = FILM.replace("5 facets", "5.000000000000001 facets")
        read_thermal(triangle(), output(ENERGY, rounded), "K")
        huge = "# energy source_W 0 boundary_flux_W 1.5e308 reaction_W -1.5e308 imbalance_W 0"
        huge_result = read_thermal(triangle(), output(huge), "K")
        self.assertEqual(huge_result.energy["boundary_flux_W"], 1.5e308)
        self.assertIsNone(huge_result.convection)

    def test_model_requires_exact_distinct_count(self):
        model = catory.ThermalModel(triangle(), 2, thickness=1)
        model.temperature(0, 10)
        energy = "# energy source_W 0 boundary_flux_W 0 reaction_W 0 imbalance_W 0"
        film = "# convection heat_W 0 neumann_flux_W 0 facets 1"

        def uniform(*lines):
            return "\n".join(("# catory thermal: T3",
                              "# solver cg jacobi iterations 1 relative_residual 0",
                              *lines, "node 1 0 0 10 0", "node 2 1 0 10 0",
                              "node 3 0 1 10 0", "element 1 0 0", ""))

        self.assertIsNone(model._read(uniform(energy), "cg").convection)
        with self.assertRaises(catory.OutputError):
            model._read(uniform(energy, film), "cg")
        model.convection("edge", 1, 10)
        model.convection("reverse", 1, 10)
        self.assertEqual(model._read(uniform(energy, film), "cg").convection.facets, 1)
        for lines in ((energy,), (energy, film.replace("facets 1", "facets 2"))):
            with self.subTest(lines=lines), self.assertRaises(catory.OutputError):
                model._read(uniform(*lines), "cg")

    def test_invalid_metadata(self):
        bad = [(ENERGY, FILM, FILM), (FILM, ENERGY), (ENERGY, "# gap", FILM),
               (ENERGY, FILM.rsplit(" ", 1)[0]), (ENERGY, FILM + " extra"),
               (ENERGY, FILM.replace("-2", "-3"))]
        wrong = ENERGY.replace("imbalance_W 0", "imbalance_W 1")
        bad.extend([(wrong,), (wrong, FILM)])
        for label in ("heat_W", "neumann_flux_W", "facets"):
            bad.append((ENERGY, FILM.replace(label, "other")))
        for value in ("nan", "inf", "-inf"):
            for power in ("-2", "5"):
                bad.append((ENERGY, FILM.replace(power, value)))
        for count in ("0", "-1", "1.5", "1.0", "+1", "1e0", "01"):
            bad.append((ENERGY, FILM.replace("facets 1", "facets " + count)))
        for lines in bad:
            with self.subTest(lines=lines), self.assertRaises(catory.OutputError):
                read_thermal(triangle(), output(*lines), "K")


def wall(dim):
    # Unit length, cross section 0.5 m², k = 2 W/(m K).
    if dim == 2:
        return catory.ThermalModel(catory.rectangle(1, 1, 2, 2), 2, thickness=0.5)
    return catory.ThermalModel(catory.box(1, 1, 0.5, 2, 2, 1), 2)


class RealBinaryRobin(unittest.TestCase):
    def check_wall(self, model, direct, left, slope, heat, facets, neumann=0, tol=1e-7):
        result = model.solve(direct=direct)
        self.assertEqual(result.method, "ldlt" if direct else "cg")
        for point, temperature in zip(model.mesh.points, result.temperature):
            self.assertAlmostEqual(temperature - left, slope * point[0], delta=tol)
        for flux in result.flux:
            self.assertAlmostEqual(flux[0], -2 * slope, delta=tol)
            for transverse in flux[1:]:
                self.assertAlmostEqual(transverse, 0, delta=tol)
        self.assertEqual(result.convection.facets, facets)
        self.assertAlmostEqual(result.convection.heat_W, heat, delta=tol)
        self.assertAlmostEqual(result.convection.neumann_flux_W, neumann, delta=tol)
        self.assertAlmostEqual(result.energy["boundary_flux_W"], heat + neumann, delta=tol)
        self.assertAlmostEqual(result.energy["reaction_W"], -heat - neumann, delta=tol)
        self.assertAlmostEqual(sum(result.reaction), -heat - neumann, delta=tol)
        self.assertAlmostEqual(result.energy["imbalance_W"], 0, delta=tol)
        self.assertEqual(result.energy["source_W"], 0)
        return result

    def test_heating_and_cooling(self):
        for dim, facets in ((2, 2), (3, 4)):
            for direct in (False, True):
                for sign in (-1, 1):
                    with self.subTest(dim=dim, direct=direct, sign=sign):
                        model = wall(dim)
                        model.temperature("xmin", 300)
                        model.convection("xmax", 2, 300 + sign * 20)
                        self.check_wall(model, direct, 300, sign * 10, sign * 10, facets)

    def test_superposed_films_and_neumann(self):
        for direct in (False, True):
            model = wall(2)
            model.temperature("xmin", 10)
            model.convection("xmax", 1, 30)
            model.convection("xmax", 3, 10)
            model.flux("xmax", 4)
            # At T(1) = 14 the films contribute (16 - 12) * 0.5 W.
            self.check_wall(model, direct, 10, 4, 2, 2, neumann=2)

    def test_two_films_without_prescribed_temperature(self):
        for dim, facets in ((2, 4), (3, 8)):
            for direct in (False, True):
                with self.subTest(dim=dim, direct=direct):
                    model = wall(dim)
                    model.convection("xmin", 4, 10)
                    model.convection("xmax", 4, 30)
                    result = self.check_wall(model, direct, 15, 10, 0, facets)
                    self.assertEqual(result.energy["reaction_W"], 0)
                    self.assertTrue(all(abs(r) <= 1e-7 for r in result.reaction))

    def test_pure_robin_with_generation(self):
        # Uniform source Q = 40 W/m³ on unit-length wall (volume 0.5 m³ => 20 W),
        # cooled by symmetric films (h = 4, ambient = 10) on xmin and xmax, no Dirichlet.
        # On Kuhn meshes, corner nodes see unequal source shares, so we check exact
        # power balance and nodal convergence to T(x) = 15 + 10 x (1 - x) on refinement.
        for dim in (2, 3):
            for direct in (False, True):
                with self.subTest(dim=dim, direct=direct):
                    errors = []
                    for n in (2, 4):
                        mesh = (catory.rectangle(1, 1, n, n) if dim == 2 else
                                catory.box(1, 1, 0.5, n, n, max(1, n // 2)))
                        model = (catory.ThermalModel(mesh, 2, thickness=0.5) if dim == 2
                                 else catory.ThermalModel(mesh, 2))
                        model.source(40.0)
                        model.convection("xmin", 4.0, 10.0)
                        model.convection("xmax", 4.0, 10.0)
                        result = model.solve(direct=direct)
                        expected_facets = 2 * n if dim == 2 else 4 * n * max(1, n // 2)
                        self.assertEqual(result.convection.facets, expected_facets)
                        self.assertAlmostEqual(result.energy["source_W"], 20.0, delta=1e-7)
                        self.assertAlmostEqual(result.convection.heat_W, -20.0, delta=1e-7)
                        self.assertAlmostEqual(result.convection.neumann_flux_W, 0.0, delta=1e-9)
                        self.assertAlmostEqual(result.energy["boundary_flux_W"], -20.0, delta=1e-7)
                        self.assertEqual(result.energy["reaction_W"], 0.0)
                        self.assertAlmostEqual(result.energy["imbalance_W"], 0.0, delta=1e-7)
                        self.assertTrue(all(abs(r) <= 1e-7 for r in result.reaction))
                        errors.append(max(
                            abs(temp - (15.0 + 10.0 * point[0] * (1.0 - point[0])))
                            for point, temp in zip(mesh.points, result.temperature)))
                    self.assertLess(errors[1], errors[0])
                    self.assertLess(errors[1], 0.35)

    def test_extreme_flux_cancellation_with_film(self):
        # Opposed 1e20 W/m² fluxes on the same boundary cancel exactly alongside a film.
        for direct in (False, True):
            with self.subTest(direct=direct):
                model = wall(2)
                model.temperature("xmin", 10.0)
                model.flux("xmax", 1e20)
                model.flux("xmax", 4.0)
                model.flux("xmax", -1e20)
                model.convection("xmax", 1.0, 30.0)
                model.convection("xmax", 3.0, 10.0)
                self.check_wall(model, direct, 10, 4, 2, 2, neumann=2)

    def test_common_temperature_offset(self):
        for direct in (False, True):
            model = wall(2)
            model.temperature("xmin", 1e9)
            model.convection("xmax", 2, 1e9 + 20)
            self.check_wall(model, direct, 1e9, 10, 10, 2, tol=1e-5)

    def test_consistent_nodal_reactions_at_zero_net_heat(self):
        # Conduction contributes (-4, 4, 0) and (-3, 1, 2, 0).
        # Integrating h*(T-1) against each shape function adds (-2, 2)
        # on the unit edge and (-1, 0, 1) on the half-unit face.
        for direct in (False, True):
            edge = catory.ThermalModel(triangle(), 4, thickness=1)
            edge.temperature(0, 0)
            edge.temperature(1, 2)
            edge.convection("edge", 12, 1)
            face = catory.ThermalModel(tetrahedron(), 6)
            for node in range(3):
                face.temperature(node, node)
            face.convection("face", 24, 1)
            for model, expected in ((edge, [-6, 6, 0]), (face, [-4, 1, 3, 0])):
                with self.subTest(dim=model.mesh.dim, direct=direct):
                    result = model.solve(direct=direct)
                    self.assertAlmostEqual(result.convection.heat_W, 0)
                    self.assertEqual(len(result.reaction), len(expected))
                    for actual, target in zip(result.reaction, expected):
                        self.assertAlmostEqual(actual, target)

    def test_disconnected_components(self):
        mesh = catory.Mesh([(0, 0), (1, 0), (0, 1), (2, 0), (3, 0), (2, 1)],
                           [(0, 1, 2), (3, 4, 5)], {"second": [(3, 4)]})
        for direct in (False, True):
            model = catory.ThermalModel(mesh, 2, thickness=1)
            model.temperature(0, 20)
            with self.assertRaises(catory.InputRejected):
                model.solve(direct=direct)
            model.convection("second", 4, 30)
            result = model.solve(direct=direct)
            for actual, target in zip(result.temperature, [20] * 3 + [30] * 3):
                self.assertAlmostEqual(actual, target)


if __name__ == "__main__":
    unittest.main()
