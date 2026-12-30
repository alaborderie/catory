import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402


def mechanical(mesh):
    if mesh.dim == 2:
        return catory.PlaneModel(mesh, 200e9, 0.25, 0.25)
    return catory.SolidModel(mesh, 200e9, 0.25)


def small_meshes():
    return catory.rectangle(1, 1, 1, 1), catory.box(1, 1, 1, 1, 1, 1)


def individual(model, rows):
    for row in rows:
        model.force(*row)
    return model.to_text()


class ForceManySyntheticTests(unittest.TestCase):
    def test_input_forms(self):
        for mesh in small_meshes():
            rows = [(3, 1.5, None), (0, None, -2), (1, 4, 5)]
            if mesh.dim == 3:
                rows = [(3, 1.5, None, -3), (0, None, -2, None),
                        (1, 4, 5, 6), (2, None, None, 7)]
            pairs = [(row[0], row[1:]) for row in rows]
            expected = individual(mechanical(mesh), rows)
            for kind, loads in (("mapping", dict(pairs)), ("flat", rows),
                                ("nested", pairs), ("generator", (r for r in rows)),
                                ("nested generator", (p for p in pairs))):
                with self.subTest(dim=mesh.dim, kind=kind):
                    model = mechanical(mesh)
                    model.force_many(loads)
                    self.assertEqual(model.to_text(), expected)

    def test_split_terms_keep_order_and_empty_batches_keep_prior_loads(self):
        for mesh in small_meshes():
            with self.subTest(dim=mesh.dim):
                rows = [row[:mesh.dim + 1] for row in (
                    (1, 1e16, None, 2), (2, None, 4, None),
                    (1, -1e16, 5, None), (1, 1, None, -1))]
                model = mechanical(mesh)
                model.force(*rows[0])
                model.force_many(row for row in rows[1:])
                expected = individual(mechanical(mesh), rows)
                self.assertEqual(model.to_text(), expected)
                for empty in ([], {}):
                    model.force_many(empty)
                    self.assertEqual(model.to_text(), expected)

    def assert_atomic_refusal(self, model, loads, error=catory.ModelError):
        before = model.to_text()
        with self.assertRaises(error):
            model.force_many(loads)
        self.assertEqual(model.to_text(), before)

    def test_invalid_last_entry(self):
        for mesh in small_meshes():
            model = mechanical(mesh)
            model.force(0, fx=9)
            values = tuple(range(1, mesh.dim + 1))
            first = (1, *values)
            invalid = [
                (len(mesh.points), *values), (-1, *values), (True, *values),
                (2, *values[:-1], math.nan), (2, math.inf, *values[1:]),
                (2, *((None,) * mesh.dim)), (2,), (2, values[:-1]),
                (2, *values, 7), set(range(mesh.dim + 1)), (2, set(values)),
                "123", b"123", (2, "12"), (2, b"12"),
                dict.fromkeys(range(mesh.dim + 1)), (2, dict.fromkeys(values)),
            ]
            if mesh.dim == 2:
                invalid.append((2, (1, 2, 3)))
            for bad in invalid:
                with self.subTest(dim=mesh.dim, entry=bad):
                    self.assert_atomic_refusal(model, [first, bad])
            for batch in ({first}, "123", b"123", {1: values, 2: set(values)}):
                with self.subTest(dim=mesh.dim, batch=batch):
                    self.assert_atomic_refusal(model, batch)

    def test_platen_only_restricts_vertical_force(self):
        mesh = catory.rectangle(1, 1, 1, 1)

        def platen():
            model = catory.PlaneModel(mesh, 200e9, 0.25, 0.25,
                                      at2=(2700., 0.1, 1e-6), at2_spectral=True)
            model.at2_platen(3, uy=-1e-4)
            return model

        model = platen()
        self.assert_atomic_refusal(model, [(1, 2, 3), (3, None, -1)])
        model.force_many([(3, 4, None)])
        self.assertEqual(model.to_text(), individual(platen(), [(3, 4, None)]))

    def test_generator_failure(self):
        def broken(row):
            yield row
            raise RuntimeError("interrupted batch")

        for mesh in small_meshes():
            with self.subTest(dim=mesh.dim):
                model = mechanical(mesh)
                model.force(0, fy=3)
                self.assert_atomic_refusal(model, broken((1, (4,) * mesh.dim)), RuntimeError)

    def test_geometry_checked_after_consumption_and_on_stale_empty_batch(self):
        for mesh in small_meshes():
            model = mechanical(mesh)
            model.force(0, fx=3)
            before = model.to_text()
            row = (1, (5,) * mesh.dim)
            for field in ("points", "cells"):
                data = getattr(mesh, field)
                for mode in ("during", "before", "empty"):
                    with self.subTest(dim=mesh.dim, field=field, mode=mode):
                        saved = data[:]
                        consumed = []

                        def changing():
                            yield row
                            data.reverse()
                            yield row
                            consumed.append(True)

                        try:
                            if mode == "during":
                                loads = changing()
                            else:
                                data.reverse()
                                loads = [] if mode == "empty" else [row]
                            with self.assertRaises(catory.ModelError):
                                model.force_many(loads)
                        finally:
                            data[:] = saved
                        if mode == "during":
                            self.assertEqual(consumed, [True])
                        self.assertEqual(model.to_text(), before)

    def test_geometry_check_count(self):
        for mesh in (catory.rectangle(1, 1, 20, 20), catory.box(1, 1, 1, 5, 5, 5)):
            for count in (10, 400):
                with self.subTest(dim=mesh.dim, count=count):
                    batch, single = mechanical(mesh), mechanical(mesh)
                    rows = [(i % len(mesh.points), *((i + 1,) * mesh.dim))
                            for i in range(count)]
                    with patch.object(mesh, "_matches_geometry",
                                      wraps=mesh._matches_geometry) as guard:
                        batch.force_many(rows)
                        self.assertEqual(guard.call_count, 1)
                        guard.reset_mock()
                        for row in rows:
                            single.force(*row)
                        self.assertEqual(guard.call_count, count)
                    self.assertEqual(batch.to_text(), single.to_text())


class ForceManyRealSolverTests(unittest.TestCase):
    def solve_batch(self, build, rows):
        model = build()
        model.force_many(rows)
        self.assertEqual(model.to_text(), individual(build(), rows))
        return model.solve()

    def max_error(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        errors = []
        for row, target in zip(actual, expected):
            self.assertEqual(len(row), len(target))
            for value, reference in zip(row, target):
                self.assertTrue(math.isfinite(value))
                errors.append(abs(value - reference))
        return max(errors)

    def test_plane_pure_shear_and_permuted_edge_forces(self):
        points = [(i, j) for j in range(3) for i in range(3)]
        cells = [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4),
                 (3, 4, 7), (3, 7, 6), (4, 5, 8), (4, 8, 7)]
        mesh = catory.Mesh(points, cells)

        def build():
            model = mechanical(mesh)
            model.fix(0, ux=0., uy=0.)
            model.fix(2, uy=0.)
            return model

        # Integrated T3 forces on free DOFs, with the top midpoint split.
        rows = [(1, -20000, None), (2, -10000, None), (3, None, -20000),
                (5, None, 20000), (6, 10000, -10000), (7, 7500, None),
                (8, 10000, 10000), (7, 12500, None)]
        result = self.solve_batch(build, rows)
        displacement = [(1e-6 * y, 0.) for x, y in points]
        stress = [(0., 0., 80000.)] * 8
        reaction = [(0., 0.)] * 9
        reaction[0], reaction[2] = (-10000., -10000.), (0., 10000.)
        self.assertLess(self.max_error(result.displacement, displacement), 1e-12)
        self.assertLess(self.max_error(result.stress, stress), 0.1)
        self.assertLess(self.max_error(result.reaction, reaction), 0.05)
        work = math.fsum(result.displacement[node][axis] * force
                         for node, *forces in rows for axis, force in enumerate(forces)
                         if force is not None)
        self.assertAlmostEqual(0.5 * work, 0.04, delta=4e-8)

        swapped = [(1, -10000, None), (2, -20000, None)] + rows[2:]
        witness = self.solve_batch(build, swapped)
        self.assertGreater(self.max_error(witness.displacement, displacement), 1e-8)
        self.assertGreater(self.max_error(witness.stress, stress), 1000.)

    def test_solid_uniaxial_tension_and_permuted_face_forces(self):
        mesh = catory.box(1., 1., 1., 1, 1, 1)

        def build():
            model = mechanical(mesh)
            model.fix("xmin", ux=0.)
            model.fix("ymin", uy=0.)
            model.fix("zmin", uz=0.)
            return model

        # Each half-square on xmax contributes 120000 / 6 N per vertex.
        # Nodes 1 and 7 lie on the shared diagonal.
        rows = [(1, 40000, None, None), (3, 20000, None, None),
                (5, 20000, None, None), (7, 15000, None, None),
                (7, 25000, None, None)]
        result = self.solve_batch(build, rows)
        strain = 120000. / 200e9
        displacement = [(strain * x, -0.25 * strain * y, -0.25 * strain * z)
                        for x, y, z in mesh.points]
        stress = [(120000., 0., 0., 0., 0., 0.)] * 6
        self.assertLess(self.max_error(result.displacement, displacement), 1e-12)
        self.assertLess(self.max_error(result.stress, stress), 0.15)
        self.assertAlmostEqual(math.fsum(r[0] for r in result.reaction),
                               -120000., delta=0.15)

        swapped = [(1, 20000, None, None), (3, 40000, None, None)] + rows[2:]
        witness = self.solve_batch(build, swapped)
        self.assertGreater(self.max_error(witness.displacement, displacement), 1e-8)
        self.assertGreater(self.max_error(witness.stress, stress), 1000.)

    def test_unrestrained_model_rejected(self):
        model = mechanical(catory.rectangle(1, 1, 1, 1))
        model.force_many([(1, 1., None), (3, None, 2.)])
        with self.assertRaises(catory.InputRejected):
            model.solve()


if __name__ == "__main__":
    unittest.main()
