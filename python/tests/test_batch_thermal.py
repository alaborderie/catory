"""Batch thermal input contracts and independent steady conduction checks."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402


def models(mesh, unit="K"):
    thickness = 0.25 if mesh.dim == 2 else None
    return tuple(catory.ThermalModel(mesh, 3.0, thickness=thickness, temperature_unit=unit)
                 for _ in range(2))


def apply_individually(model, temperatures, sources):
    for node, value in temperatures:
        model.temperature(node, value)
    for cell, density in sources:
        model.source(density, cells=[cell])


class ThermalBatchSyntheticTests(unittest.TestCase):
    methods = ("temperature_many", "source_many")

    def seeded_model(self):
        model = catory.ThermalModel(catory.rectangle(1, 1, 2, 2), 3.0, thickness=0.25)
        model.temperature(0, 300)
        model.source(6, cells=[0])
        return model

    def test_exact_input_order_and_duplicates(self):
        plate = catory.rectangle(1, 1, 2, 2)
        cube = catory.box(1, 1, 1, 1, 1, 1)
        for mesh, unit in ((plate, "K"), (plate, "degC"), (cube, "K")):
            for form in ("mapping", "pairs", "generator", "empty list", "empty mapping"):
                with self.subTest(dim=mesh.dim, unit=unit, form=form):
                    batch, single = models(mesh, unit)
                    for model in (batch, single):
                        apply_individually(model, [(3, 303), (1, 301)], [(2, 4)])
                    temperatures = [(5, 305.5), (3, 303), (0, 300)]
                    sources = [(4, 9.5), (2, 3), (0, 12)]
                    if form.startswith("empty"):
                        temperatures, sources = [], []
                    elif form != "mapping":
                        temperatures.extend([(5, 305.5), (2, 302)])
                        sources.extend([(4, 1.5), (3, 8)])
                    apply_individually(single, temperatures, sources)
                    if form in ("mapping", "empty mapping"):
                        temperatures, sources = dict(temperatures), dict(sources)
                    elif form == "generator":
                        temperatures = (pair for pair in temperatures)
                        sources = (pair for pair in sources)
                    batch.temperature_many(temperatures)
                    batch.source_many(sources)
                    self.assertEqual(batch.to_text(), single.to_text())

    def assert_refused(self, method, values, error=catory.ModelError):
        model = self.seeded_model()
        before = model.to_text()
        with self.assertRaises(error):
            getattr(model, method)(values)
        self.assertEqual(model.to_text(), before)

    def test_late_temperature_conflicts_are_atomic(self):
        for node in (1, 0):
            with self.subTest(node=node):
                self.assert_refused("temperature_many", [(1, 301), (2, 302), (node, 399)])

    def test_invalid_last_entry_is_atomic(self):
        for method in self.methods:
            limit = 9 if method == "temperature_many" else 8
            for entry in ((limit, 300), (-1, 300), (True, 301), (2, float("nan")),
                          (2, float("inf")), (2, "hot"), {2, 300}, "23", b"23",
                          (2,), (2, 300, 1), {2: 10, 3: 20}):
                with self.subTest(method=method, entry=entry):
                    self.assert_refused(method, [(1, 301), entry])

    def test_unordered_and_text_batches_are_refused(self):
        for method in self.methods:
            for values in ({(1, 301), (2, 302)}, "12", b"12"):
                with self.subTest(method=method, values=values):
                    self.assert_refused(method, values)

    def test_generator_failure_is_atomic(self):
        def broken():
            yield 1, 301
            raise RuntimeError("interrupted batch")

        for method in self.methods:
            with self.subTest(method=method):
                self.assert_refused(method, broken(), RuntimeError)

    def test_geometry_checked_after_consuming_generator(self):
        for method in self.methods:
            for attribute in ("points", "cells"):
                with self.subTest(method=method, attribute=attribute):
                    model = self.seeded_model()
                    before = model.to_text()
                    geometry = getattr(model.mesh, attribute)
                    consumed = []

                    def changing():
                        yield 1, 301
                        geometry.reverse()
                        yield 2, 302
                        consumed.append(True)

                    with self.assertRaises(catory.ModelError):
                        getattr(model, method)(changing())
                    self.assertEqual(consumed, [True])
                    geometry.reverse()
                    self.assertEqual(model.to_text(), before)

    def test_stale_geometry_rejected_even_for_empty_batches(self):
        for method in self.methods:
            for attribute in ("points", "cells"):
                for values in ([], {}, [(1, 301)]):
                    with self.subTest(method=method, attribute=attribute, values=values):
                        model = self.seeded_model()
                        before = model.to_text()
                        geometry = getattr(model.mesh, attribute)
                        geometry.reverse()
                        with self.assertRaises(catory.ModelError):
                            getattr(model, method)(values)
                        geometry.reverse()
                        self.assertEqual(model.to_text(), before)

    def test_geometry_guard_count(self):
        mesh = catory.rectangle(1, 1, 20, 20)
        for count in (10, 400):
            entries = [(i, 300 + i) for i in range(count)]
            for method in self.methods:
                with self.subTest(method=method, count=count):
                    batch, single = models(mesh)
                    with patch.object(mesh, "_matches_geometry", wraps=mesh._matches_geometry) as guard:
                        getattr(batch, method)(entries)
                        self.assertEqual(guard.call_count, 1)
                        guard.reset_mock()
                        if method == "temperature_many":
                            apply_individually(single, entries, [])
                            # temperature checks on entry and again in _prescribe.
                            self.assertEqual(guard.call_count, 2 * count)
                        else:
                            apply_individually(single, [], entries)
                            self.assertEqual(guard.call_count, count)
                    self.assertEqual(batch.to_text(), single.to_text())


class ThermalBatchRealSolverTests(unittest.TestCase):
    def solve_plate(self, swap=False):
        points = [(i, j) for j in range(3) for i in range(3)]
        cells = [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4),
                 (3, 4, 7), (3, 7, 6), (4, 5, 8), (4, 8, 7)]
        batch, single = models(catory.Mesh(points, cells))
        temperatures = [(i, 300 + 2*x - 3*y) for i, (x, y) in enumerate(points) if i != 4]
        temperatures.append(temperatures[1])
        q = [6 * (e + 1) for e in range(8)]
        if swap:
            q[0], q[2] = q[2], q[0]
        sources = list(enumerate(q))
        sources[3:4] = [(3, 9), (3, 15)]
        batch.temperature_many(temperatures)
        batch.source_many(sources)
        apply_individually(single, temperatures, sources)
        self.assertEqual(batch.to_text(), single.to_text())
        result = batch.solve()
        self.assertAlmostEqual(sum(result.reaction), -27.0)
        self.assertAlmostEqual(result.energy["source_W"], 27.0)
        self.assertAlmostEqual(result.energy["reaction_W"], -27.0)
        self.assertAlmostEqual(result.energy["boundary_flux_W"], 0.0)
        self.assertAlmostEqual(result.energy["imbalance_W"], 0.0)
        return result

    def test_distinct_triangle_sources(self):
        result = self.solve_plate()
        temperatures = (300, 302, 304, 297, 301.25, 301, 294, 296, 298)
        # Independent T3 weak residual KT - f, in W, including the free centre.
        reactions = (-0.375, -1.4375, 1.125, -6.4375, 0, -3.6875, -3.375, -8.6875, -4.125)
        self.assertEqual(len(result.temperature), 9)
        self.assertEqual(len(result.reaction), 9)
        for node in range(9):
            with self.subTest(node=node):
                self.assertAlmostEqual(result.temperature[node], temperatures[node])
                self.assertAlmostEqual(result.reaction[node], reactions[node])

    def test_swapping_equal_volume_sources_changes_centre_temperature(self):
        result = self.solve_plate(swap=True)
        self.assertAlmostEqual(result.temperature[4], 301.25 + 1 / 6)

    def test_affine_box_with_cancelling_sources(self):
        mesh = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        batch, single = models(mesh)
        temperatures = {i: 300 for i in mesh.nodes("xmin")}
        sources = [(0, 12), (1, 6), (0, -12), (1, -6)]
        batch.temperature_many(temperatures)
        batch.source_many(sources)
        apply_individually(single, temperatures.items(), sources)
        for model in (batch, single):
            model.flux("xmax", 6)
        self.assertEqual(batch.to_text(), single.to_text())
        result = batch.solve()
        for i, (x, _, _) in enumerate(mesh.points):
            self.assertAlmostEqual(result.temperature[i], 300 + 2*x)

    def test_source_without_temperature_is_rejected(self):
        model = catory.ThermalModel(catory.rectangle(1, 1, 1, 1), 3.0, thickness=0.25)
        model.source_many({0: 6, 1: 12})
        with self.assertRaises(catory.InputRejected):
            model.solve()


if __name__ == "__main__":
    unittest.main()
