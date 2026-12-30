"""Model-aware physical verification tests for transient ThermalModel._read.

Only `TestTransientBalanceRealBinary` invokes the real `thermal` binary.
"""

from fractions import Fraction as F
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402


def _modal_oracle(d, dt=F(1, 4), steps=4):
    """Exact Backward Euler 2-mode reference on the unit simplex [0, e1..ed]."""
    v = F(1, math.factorial(d))
    b = 2 * d * v
    m = 12 * v / ((d + 1) * (d + 2))
    mean, swing = F(30), F(6)
    for n in range(1, steps + 1):
        prev = mean
        mean = 15 + (prev - 15) * (d + 1) * m / ((d + 1) * m + dt * 4 * v)
        swing *= m / (m + dt * (2 * v + b / (d * (d + 1))))
        reaction = d * (m * (mean - prev) / dt + 2 * v * (20 - mean))
        storage = 12 * v * d * (mean - prev) / ((d + 1) * dt)
        temps = [mean + swing, mean - swing] + [mean] * (d - 2)
        yield n, temps, reaction, storage


def _simplex_model(d):
    points = [(0,) * d] + [tuple(int(i == j) for j in range(d)) for i in range(d)]
    mesh = catory.Mesh(points, [tuple(range(d + 1))], {"film": [tuple(range(1, d + 1))]})
    model = catory.ThermalModel(mesh, 2.0, thickness=1.0 if d == 2 else None)
    model.temperature(0, 20.0)
    model.convection("film", 2.0 / math.sqrt(d), 10.0)
    model.heat_capacity(12.0)
    for i, val in enumerate([20.0, 36.0, 24.0, 30.0][:d + 1]):
        model.initial_temperature(i, val)
    model.transient(0.25, 4)
    return points, model


def _build_history(d, points, change=None):
    lines = [
        f"# catory thermal: dimension {d} nodes {d + 1} elements 1 parts 1",
        f"# dofs total {d + 1} free {d}",
        "# transient scheme backward_euler dt 0.25 steps 4",
    ]
    for n, t_free, r0, storage in _modal_oracle(d):
        temps = [F(20)] + list(t_free)
        flux = [-2 * (x - temps[0]) for x in temps[1:]]
        reactions = [r0] + [F(0)] * d
        heat = storage - r0
        source = F(0)
        neumann = F(0)
        if n == 2:
            if change == "swap":
                temps[1], temps[2] = temps[2], temps[1]
                flux[0], flux[1] = flux[1], flux[0]
            elif change == "fixed":
                temps[0] += 1
            elif change == "free":
                temps[1] += 1
            elif change == "fourier":
                flux[0] *= -1
            elif change == "transfer":
                reactions[0] += 1
                reactions[1] -= 1
            elif change == "reaction":
                reactions[0] += 10
            elif change == "source":
                source = F(2)
                storage += 2
            elif change == "film":
                heat -= 1
                neumann += 1
            elif change == "storage":
                storage += 3
                r0 += 3
                reactions[0] += 3
            elif change == "free_residual_only":
                reactions[1] += 1
        lines.extend([
            f"# step {n} time_s {n / 4}",
            "# solver cg jacobi iterations 2 relative_residual 0",
            f"# energy source_W {float(source)} boundary_flux_W {float(heat + neumann)} "
            f"reaction_W {float(r0)} storage_W {float(storage)} imbalance_W 0",
            f"# convection heat_W {float(heat)} neumann_flux_W {float(neumann)} facets 1",
        ])
        for i, p in enumerate(points):
            lines.append(" ".join(map(str, ("node", i + 1, *p, float(temps[i]), float(reactions[i])))))
        lines.append("element 1 " + " ".join(str(float(q)) for q in flux))
    return "\n".join(lines) + "\n"


class TestTransientBalanceOffline(unittest.TestCase):
    def test_controls_and_all_mutations_2d_and_3d(self):
        mutations = (
            "swap", "fixed", "free", "fourier", "transfer",
            "reaction", "source", "film", "storage", "free_residual_only",
        )
        for dim in (2, 3):
            points, model = _simplex_model(dim)
            res = model._read(_build_history(dim, points, change=None), "cg")
            self.assertEqual(len(res.steps), 4)
            for name in mutations:
                with self.subTest(dim=dim, mutation=name):
                    with self.assertRaises(catory.OutputError):
                        model._read(_build_history(dim, points, change=name), "cg")

    def test_incomplete_transient_model_read_is_refused(self):
        points, _ = _simplex_model(2)
        valid_out = _build_history(2, points, change=None)
        mesh = catory.Mesh(points, [(0, 1, 2)], {"film": [(1, 2)]})
        incomplete = catory.ThermalModel(mesh, 2.0, thickness=1.0)
        incomplete.convection("film", math.sqrt(2.0), 10.0)
        incomplete.transient(0.25, 4)
        with self.assertRaises(catory.OutputError):
            incomplete._read(valid_out, "cg")

    def test_large_offset_dirichlet_error_is_refused(self):
        # B3: A 5 K Dirichlet error at 1e9 K offset must be refused even if all
        # other step fields are self-consistent for the shifted temperature.
        offset = 1e9
        points, base_model = _simplex_model(2)
        model = catory.ThermalModel(base_model.mesh, 2.0, thickness=1.0)
        model.temperature(0, offset + 20.0)
        model.convection("film", math.sqrt(2.0), offset + 10.0)
        model.heat_capacity(12.0)
        model.initial_temperature(offset + 25.0)
        model.transient(0.25, 4)
        # Build output consistent with offset + 25.0 everywhere (5 K Dirichlet shift).
        bad_lines = [
            "# catory thermal: dimension 2 nodes 3 elements 1 parts 1",
            "# dofs total 3 free 2",
            "# transient scheme backward_euler dt 0.25 steps 4",
        ]
        for n in range(1, 5):
            t_val = offset + 25.0
            bad_lines.extend([
                f"# step {n} time_s {n / 4}",
                "# solver cg jacobi iterations 1 relative_residual 0",
                "# energy source_W 0 boundary_flux_W -30 reaction_W 30 storage_W 0 imbalance_W 0",
                "# convection heat_W -30 neumann_flux_W 0 facets 1",
                f"node 1 0 0 {t_val!r} 30",
                f"node 2 1 0 {t_val!r} 0",
                f"node 3 0 1 {t_val!r} 0",
                "element 1 0 0",
            ])
        with self.assertRaises(catory.OutputError) as caught:
            model._read("\n".join(bad_lines) + "\n", "cg")
        self.assertIn("prescribed temperature", str(caught.exception))

    def test_cancelling_sources_still_catch_false_power_and_overflow_safe(self):
        # B2: Opposed 1e10 sources on the same element cancel before computing scale,
        # so a false 2x source output is refused; huge cancelling sources don't raise OverflowError.
        points = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        mesh = catory.Mesh(points, [(0, 1, 2)], {})
        model = catory.ThermalModel(mesh, 2.0, thickness=1.0)
        model.heat_capacity(12.0)
        model.source(1e10)
        model.source(-1e10)
        model.source(24.0)
        model.initial_temperature(20.0)
        model.transient(0.25, 1)
        # Model source is 24 * 0.5 = 12 W; falsified output claims 24 W (source=48).
        bad_out = (
            "# catory thermal: dimension 2 nodes 3 elements 1 parts 1\n"
            "# dofs total 3 free 3\n"
            "# transient scheme backward_euler dt 0.25 steps 1\n"
            "# step 1 time_s 0.25\n"
            "# solver cg jacobi iterations 1 relative_residual 0\n"
            "# energy source_W 24 boundary_flux_W 0 reaction_W 0 storage_W 24 imbalance_W 0\n"
            "node 1 0 0 21 0\nnode 2 1 0 21 0\nnode 3 0 1 21 0\nelement 1 0 0\n"
        )
        with self.assertRaises(catory.OutputError):
            model._read(bad_out, "cg")

        # Overflowing mass rate cv*V/dt -> OutputError (never silent acceptance).
        extreme = catory.ThermalModel(mesh, 2.0, thickness=1.0)
        extreme.heat_capacity(1e10)
        extreme.initial_temperature(20.0)
        extreme.transient(1e-300, 1)
        extreme_out = bad_out.replace("dt 0.25", "dt 1e-300").replace("time_s 0.25", "time_s 1e-300").replace("24", "0")
        with self.assertRaises(catory.OutputError):
            extreme._read(extreme_out, "cg")

    def _component_fixture(self, d, contrast, large_dt, err):
        n = d + 1
        v = 1.0 / math.factorial(d)
        cv = float(n * (n + 1))
        dt = float(2**24) if large_dt else 1.0
        points, cells = [], []
        for b in range(2 if contrast else 1):
            cells.append(tuple(range(b * n, (b + 1) * n)))
            points.extend(
                tuple(float(i == j + 1) + 3.0 * b * (j == 0) for j in range(d))
                for i in range(n)
            )
        m = catory.ThermalModel(catory.Mesh(points, cells), 1.0,
                                thickness=1.0 if d == 2 else None)
        m.heat_capacity(cv)
        m.transient(dt, 1)
        temperatures, res, flux, power = [], [], [], 0.0
        mode = [0, 1, -1] + [0] * (d - 2)
        for b, cell in enumerate(cells):
            if contrast:
                inc = float(2**28) if b else 1.0
                m.source(cv * inc, cells=[b])
                power += v * cv * inc
                a = 0.0 if b else err
                old = 0.0
            else:
                old = 1.0
                inc = 0.0
                a = 1.0 / (1.0 + dt) + err
            for i, k in zip(cell, mode):
                m.initial_temperature(i, 20.0 + k * old)
                temperatures.append(20.0 + inc + k * a)
            actual = temperatures[cell[1]] - temperatures[cell[0]]
            residual = v * (actual + (actual - old) / dt)
            res.extend(k * residual for k in mode)
            flux.append([-k * actual for k in mode[1:]])
        rows = [
            f"# catory thermal: dimension {d} nodes {len(points)} elements {len(cells)} parts 1",
            f"# dofs total {len(points)} free {len(points)}",
            f"# transient scheme backward_euler dt {dt} steps 1",
            "# step 1 time_s " + str(dt),
            f"# solver cg jacobi iterations 1 relative_residual {abs(err) if large_dt else 0}",
            f"# energy source_W {power} boundary_flux_W 0 reaction_W 0 storage_W {power} imbalance_W 0",
        ]
        for i, p in enumerate(points):
            rows.append(" ".join(map(str, ("node", i + 1, *p, temperatures[i], res[i]))))
        for i, q in enumerate(flux):
            rows.append(" ".join(map(str, ("element", i + 1, *q))))
        return m, "\n".join(rows) + "\n"

    def test_r1_large_dt_and_r2_contrasted_components_2d_and_3d(self):
        cases = (
            (True, False, 0.0, True),
            (True, False, 0.25, False),
            (False, True, 0.0, True),
            (False, True, 1e-10, True),
            (False, True, 1e-6, False),
        )
        for dim in (2, 3):
            for contrast, large_dt, err, expected_ok in cases:
                with self.subTest(dim=dim, contrast=contrast, large_dt=large_dt, err=err):
                    model, out = self._component_fixture(dim, contrast, large_dt, err)
                    if expected_ok:
                        res = model._read(out, "cg")
                        self.assertEqual(len(res.steps), 1)
                    else:
                        with self.assertRaises(catory.OutputError):
                            model._read(out, "cg")

    def test_dirichlet_separator_splits_free_groups(self):
        # Two triangles sharing only a prescribed node 0: free nodes {1, 2} and {3, 4}
        # belong to distinct topological free groups. Element 1 (hot, Q=1e9) is solved
        # exactly while element 0 (cold, Q=24) is left unheated (4 W residual per free
        # node); only per-component grouping rejects it at free node 1.
        points = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
        mesh = catory.Mesh(points, [(0, 1, 2), (0, 3, 4)], {})
        model = catory.ThermalModel(mesh, 1.0, thickness=1.0)
        model.temperature(0, 20.0)
        model.heat_capacity(12.0)
        model.source(24.0, cells=[0])
        model.source(1e9, cells=[1])
        model.initial_temperature(20.0)
        model.transient(1.0, 1)
        s0 = 0.5 * 24.0
        s1 = 0.5 * 1e9
        x = (s1 / 3.0) / 2.0
        t_hot = 20.0 + x
        r0 = -(s0 + s1) / 3.0
        storage = 4.0 * x
        imbalance = (s0 + s1) + r0 - storage
        bad = (
            "# catory thermal: dimension 2 nodes 5 elements 2 parts 1\n"
            "# dofs total 5 free 4\n"
            "# transient scheme backward_euler dt 1.0 steps 1\n"
            "# step 1 time_s 1.0\n"
            "# solver cg jacobi iterations 1 relative_residual 0\n"
            f"# energy source_W {s0 + s1} boundary_flux_W 0 reaction_W {r0!r} "
            f"storage_W {storage!r} imbalance_W {imbalance!r}\n"
            f"node 1 0.0 0.0 20.0 {r0!r}\n"
            "node 2 1.0 0.0 20.0 -4.0\n"
            "node 3 0.0 1.0 20.0 -4.0\n"
            f"node 4 -1.0 0.0 {t_hot!r} 0.0\n"
            f"node 5 0.0 -1.0 {t_hot!r} 0.0\n"
            "element 1 0.0 0.0\n"
            f"element 2 {x!r} {x!r}\n"
        )
        with self.assertRaisesRegex(catory.OutputError, "free node 1"):
            model._read(bad, "cg")


class TestTransientBalanceRealBinary(unittest.TestCase):
    def test_simplex_2d_and_3d_cg_and_direct(self):
        for dim in (2, 3):
            _, model = _simplex_model(dim)
            for direct in (False, True):
                with self.subTest(dim=dim, direct=direct):
                    res = model.solve(direct=direct)
                    self.assertEqual(len(res.steps), 4)

    def test_heterogeneous_mixed_loads_2d_and_3d(self):
        for dim in (2, 3):
            mesh = (catory.rectangle(1.0, 0.5, 4, 2) if dim == 2 else
                    catory.box(1.0, 0.5, 0.5, 4, 2, 2))
            left = mesh.cell_group([
                e for e, c in enumerate(mesh.cells)
                if sum(mesh.points[i][0] for i in c) / len(c) < 0.5
            ])
            right = mesh.cell_group([e for e in range(len(mesh.cells)) if e not in left.cells])
            for direct in (False, True):
                with self.subTest(dim=dim, direct=direct):
                    model = catory.ThermalModel(mesh, 2.0, thickness=0.25 if dim == 2 else None)
                    model.assign_material(left, catory.Material(conductivity=2.0))
                    model.assign_material(right, catory.Material(conductivity=7.0))
                    model.heat_capacity(10.0)
                    model.heat_capacity(25.0, right)
                    model.temperature("xmin", 20.0)
                    model.convection("xmax", 8.0, 50.0)
                    model.flux("ymax", 15.0)
                    model.source(30.0, list(left.cells))
                    model.initial_temperature(25.0)
                    model.transient(0.1, 4)
                    res = model.solve(direct=direct)
                    self.assertEqual(len(res.steps), 4)

    def test_stiff_small_dt_and_large_offset(self):
        mesh = catory.rectangle(1.0, 0.5, 8, 2)
        for direct in (False, True):
            with self.subTest(case="stiff_dt", direct=direct):
                model = catory.ThermalModel(mesh, 1.0, thickness=1.0)
                model.heat_capacity(12.0)
                model.temperature("xmin", 0.0)
                model.temperature("xmax", 100.0)
                for i, p in enumerate(mesh.points):
                    t0 = 0.0 if p[0] == 0.0 else (100.0 if p[0] == 1.0 else 50.0)
                    model.initial_temperature(i, t0)
                model.transient(1e-8, 3)
                res = model.solve(direct=direct)
                self.assertEqual(len(res.steps), 3)

            with self.subTest(case="large_offset_1e9", direct=direct):
                offset = 1e9
                _, model = _simplex_model(2)
                m = catory.ThermalModel(model.mesh, 2.0, thickness=1.0)
                m.temperature(0, offset + 20.0)
                m.convection("film", math.sqrt(2.0), offset + 10.0)
                m.heat_capacity(12.0)
                for i, val in enumerate((20.0, 36.0, 24.0)):
                    m.initial_temperature(i, offset + val)
                m.transient(0.25, 4)
                res = m.solve(direct=direct)
                self.assertEqual(len(res.steps), 4)

    def test_pure_adiabatic_2d_and_3d(self):
        for dim in (2, 3):
            mesh = (catory.rectangle(1.0, 1.0, 2, 2) if dim == 2 else
                    catory.box(1.0, 1.0, 0.5, 2, 2, 1))
            for direct in (False, True):
                with self.subTest(dim=dim, direct=direct):
                    model = catory.ThermalModel(mesh, 2.0, thickness=0.5 if dim == 2 else None)
                    model.heat_capacity(12.0)
                    model.source(24.0)
                    for i, p in enumerate(mesh.points):
                        model.initial_temperature(i, 20.0 + 10.0 * p[0])
                    model.transient(0.25, 4)
                    res = model.solve(direct=direct)
                    self.assertEqual(len(res.steps), 4)

    def test_thermal_front_cg_long_bar_is_accepted(self):
        # B1 regression: sharp thermal front on 20-division bar in default CG
        # has tiny local nodal scale far from xmin; must be accepted without false rejection.
        mesh = catory.rectangle(1.0, 0.05, 20, 1)
        for direct in (False, True):
            with self.subTest(direct=direct):
                model = catory.ThermalModel(mesh, 1.5, thickness=1.0)
                model.heat_capacity(2.4e6)
                model.temperature("xmin", 100.0)
                model.initial_temperature(20.0)
                model.transient(600.0, 3)
                res = model.solve(direct=direct)
                self.assertEqual(len(res.steps), 3)
                self.assertAlmostEqual(res.temperature[0], 100.0, delta=1e-12)
                self.assertGreater(res.temperature[0], res.temperature[-1])

    def test_large_dt_equilibration_and_dirichlet_separated_contrast(self):
        # R1 real binary: aluminium plate equilibrating in a single huge step (dt/tau >> 1e4).
        mesh_al = catory.rectangle(0.005, 0.001, 20, 4)
        for direct in (False, True):
            with self.subTest(case="large_dt_aluminium", direct=direct):
                model = catory.ThermalModel(mesh_al, 200.0, thickness=1.0)
                model.heat_capacity(2.4e6)
                model.temperature("xmin", 100.0)
                model.initial_temperature(20.0)
                model.transient(3600.0, 2)
                res = model.solve(direct=direct)
                self.assertEqual(len(res.steps), 2)
                self.assertAlmostEqual(min(res.temperature), 100.0, delta=1e-4)
                self.assertAlmostEqual(max(res.temperature), 100.0, delta=1e-4)

        # R2 real binary: two components separated by a Dirichlet node with 1e7 source contrast.
        points = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
        mesh_sep = catory.Mesh(points, [(0, 1, 2), (0, 3, 4)], {})
        for direct in (False, True):
            with self.subTest(case="dirichlet_separated_contrast", direct=direct):
                model = catory.ThermalModel(mesh_sep, 2.0, thickness=1.0)
                model.temperature(0, 20.0)
                model.heat_capacity(12.0)
                model.source(24.0, cells=[0])
                model.source(2.4e8, cells=[1])
                model.initial_temperature(20.0)
                model.transient(0.25, 3)
                res = model.solve(direct=direct)
                self.assertEqual(len(res.steps), 3)
                self.assertGreater(res.temperature[1], 20.0)
                self.assertGreater(res.temperature[3], res.temperature[1])


if __name__ == "__main__":
    unittest.main()
