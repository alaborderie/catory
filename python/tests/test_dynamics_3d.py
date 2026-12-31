"""Tests for the pure-Python 3D T4 transient Newmark-beta solver."""

import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402


L = 1.0
SIDE = 0.1
AREA = SIDE * SIDE
E = 200.0e9
RHO = 8000.0


def _axial_bar(nx, *, length=L, side=SIDE):
    """Fixed-free T4 box bar with y,z constrained and x fixed at x=0."""
    mesh = catory.box(length, side, side, nx, 1, 1)
    xmin = set(mesh.nodes("xmin"))
    fixed = []
    for node in range(len(mesh.points)):
        fixed.append((node, "y"))
        fixed.append((node, "z"))
        if node in xmin:
            fixed.append((node, "x"))
    return mesh, fixed


class EnergyConservation(unittest.TestCase):
    def test_free_undamped_vibration_conserves_total_energy(self):
        mesh, fixed = _axial_bar(3)
        fixed_set = set(fixed)
        initial = {}
        for node, (x, _y, _z) in enumerate(mesh.points):
            if (node, "x") not in fixed_set:
                initial[(node, "x")] = 1.0e-4 * math.sin(math.pi * x / 2.0)
        result = catory.solve_transient_3d(
            mesh,
            young_Pa=E,
            poisson=0.0,
            density_kg_m3=RHO,
            fixed_dofs=fixed,
            dt_s=1.0e-6,
            n_steps=40,
            initial_displacements=initial,
            beta=0.25,
            gamma=0.5,
        )
        self.assertEqual(len(result.steps), 41)
        self.assertEqual(result.steps[0].time_s, 0.0)
        self.assertEqual(result.steps[0].step, 0)
        self.assertEqual(result.steps[-1].step, 40)
        initial_energy = result.steps[0].total_energy_J
        self.assertGreater(initial_energy, 0.0)
        for step in result.steps:
            self.assertLessEqual(step.relative_residual, 1e-10)
            drift = abs(step.total_energy_J - initial_energy) / initial_energy
            self.assertLess(drift, 1e-11)
            self.assertEqual(
                step.total_energy_J,
                step.kinetic_energy_J + step.strain_energy_J)
            self.assertGreaterEqual(step.kinetic_energy_J, 0.0)
            self.assertGreaterEqual(step.strain_energy_J, 0.0)
        # Fixed degrees of freedom remain exactly zero.
        fixed_nodes = {node for node, _axis in fixed}
        for step in result.steps:
            for node in fixed_nodes:
                row = step.displacements[node]
                self.assertEqual(row[1], 0.0)
                self.assertEqual(row[2], 0.0)
                if node in set(mesh.nodes("xmin")):
                    self.assertEqual(row[0], 0.0)
        self.assertGreater(result.steps[0].max_displacement_m, 0.0)


class AnalyticalBar(unittest.TestCase):
    def test_first_mode_period_matches_analytical_bar(self):
        nx = 16
        mesh, fixed = _axial_bar(nx)
        fixed_set = set(fixed)
        initial = {}
        for node, (x, _y, _z) in enumerate(mesh.points):
            if (node, "x") not in fixed_set:
                initial[(node, "x")] = 1.0e-5 * math.sin(math.pi * x / (2.0 * L))
        period = 4.0 * L / math.sqrt(E / RHO)
        dt = period / 200.0
        result = catory.solve_transient_3d(
            mesh,
            young_Pa=E,
            poisson=0.0,
            density_kg_m3=RHO,
            fixed_dofs=fixed,
            dt_s=dt,
            n_steps=400,
            initial_displacements=initial,
        )
        xmax = mesh.nodes("xmax")
        tip = max(xmax, key=lambda node: mesh.points[node][1])
        values = [step.displacements[tip][0] for step in result.steps]
        first_negative = next(i for i, value in enumerate(values) if value < 0.0)
        crossing_one = (
            first_negative - 1
            + values[first_negative - 1]
            / (values[first_negative - 1] - values[first_negative])
        ) * dt
        next_positive = next(
            i for i, value in enumerate(values)
            if i > first_negative and value > 0.0)
        crossing_two = (
            next_positive - 1
            + values[next_positive - 1]
            / (values[next_positive - 1] - values[next_positive])
        ) * dt
        measured = 2.0 * (crossing_two - crossing_one)
        self.assertLess(abs(measured / period - 1.0), 0.01)
        for step in result.steps:
            self.assertLessEqual(step.relative_residual, 1e-10)
        initial_energy = result.steps[0].total_energy_J
        for step in result.steps:
            drift = abs(step.total_energy_J - initial_energy) / initial_energy
            self.assertLess(drift, 1e-11)

    def test_rayleigh_damping_monotonically_decays_energy(self):
        mesh, fixed = _axial_bar(4)
        fixed_set = set(fixed)
        initial = {}
        for node, (x, _y, _z) in enumerate(mesh.points):
            if (node, "x") not in fixed_set:
                initial[(node, "x")] = 1.0e-5 * math.sin(math.pi * x / (2.0 * L))
        period = 4.0 * L / math.sqrt(E / RHO)
        result = catory.solve_transient_3d(
            mesh,
            young_Pa=E,
            poisson=0.0,
            density_kg_m3=RHO,
            fixed_dofs=fixed,
            dt_s=period / 100.0,
            n_steps=200,
            initial_displacements=initial,
            rayleigh_alpha=1.0e4,
            rayleigh_beta=0.0,
        )
        energies = [step.total_energy_J for step in result.steps]
        self.assertLess(energies[-1], energies[0])
        for previous, current in zip(energies, energies[1:]):
            self.assertLessEqual(current, previous)
            self.assertGreaterEqual(current, 0.0)
        for step in result.steps:
            self.assertLessEqual(step.relative_residual, 1e-10)


class StepForce(unittest.TestCase):
    def test_step_force_overshoot_and_damped_static_limit(self):
        nx = 6
        mesh, fixed = _axial_bar(nx)
        xmax = mesh.nodes("xmax")
        force = 1.0e5
        total_area = AREA
        static = force * L / (E * total_area)
        forces = {(node, "x"): force / len(xmax) for node in xmax}
        period = 4.0 * L / math.sqrt(E / RHO)
        dt = period / 100.0
        tip = max(xmax, key=lambda node: mesh.points[node][1])
        undamped = catory.solve_transient_3d(
            mesh,
            young_Pa=E,
            poisson=0.0,
            density_kg_m3=RHO,
            fixed_dofs=fixed,
            dt_s=dt,
            n_steps=400,
            nodal_forces=forces,
        )
        maximum = max(
            step.displacements[tip][0] for step in undamped.steps)
        self.assertGreater(maximum, 1.8 * static)
        self.assertLess(maximum, 2.1 * static)
        damped = catory.solve_transient_3d(
            mesh,
            young_Pa=E,
            poisson=0.0,
            density_kg_m3=RHO,
            fixed_dofs=fixed,
            dt_s=dt,
            n_steps=400,
            nodal_forces=forces,
            rayleigh_alpha=1.0e4,
            rayleigh_beta=0.0,
        )
        final = damped.steps[-1].displacements[tip][0]
        self.assertLess(abs(final / static - 1.0), 0.02)
        for step in undamped.steps + damped.steps:
            self.assertLessEqual(step.relative_residual, 1e-10)
        # A force callable is evaluated at each step time.
        seen_times = []

        def load(time):
            seen_times.append(time)
            return forces

        callable_result = catory.solve_transient_3d(
            mesh,
            young_Pa=E,
            poisson=0.0,
            density_kg_m3=RHO,
            fixed_dofs=fixed,
            dt_s=dt,
            n_steps=3,
            nodal_forces=load,
        )
        self.assertEqual(seen_times, [0.0, dt, 2.0 * dt, 3.0 * dt])
        self.assertEqual(len(callable_result.steps), 4)
        for step, expected_time in zip(callable_result.steps, seen_times):
            self.assertEqual(step.time_s, expected_time)


class FormulationsAndJSON(unittest.TestCase):
    def test_consistent_and_lumped_mass_coherence(self):
        mesh, fixed = _axial_bar(2)
        fixed_set = set(fixed)
        initial = {}
        for node, (x, _y, _z) in enumerate(mesh.points):
            if (node, "x") not in fixed_set:
                initial[(node, "x")] = 1.0e-6 * math.sin(math.pi * x / 2.0)
        period = 4.0 * L / math.sqrt(E / RHO)
        common = dict(
            young_Pa=E,
            poisson=0.0,
            density_kg_m3=RHO,
            fixed_dofs=fixed,
            dt_s=period / 100.0,
            n_steps=4,
            initial_displacements=initial,
        )
        consistent = catory.solve_transient_3d(
            mesh, mass_formulation="consistent", **common)
        lumped = catory.solve_transient_3d(
            mesh, mass_formulation="lumped", **common)
        self.assertEqual(consistent.mass_formulation, "consistent")
        self.assertEqual(lumped.mass_formulation, "lumped")
        self.assertEqual(consistent.n_free_dofs, lumped.n_free_dofs)
        self.assertEqual(consistent.n_nodes, lumped.n_nodes)
        self.assertEqual(consistent.n_elements, lumped.n_elements)
        self.assertAlmostEqual(
            consistent.total_mass_kg, RHO * L * AREA, places=12)
        self.assertAlmostEqual(
            consistent.total_mass_kg, lumped.total_mass_kg, places=12)
        for result in (consistent, lumped):
            self.assertEqual(len(result.steps), 5)
            for step in result.steps:
                self.assertLessEqual(step.relative_residual, 1e-10)
                self.assertGreater(step.total_energy_J, 0.0)
        # The two mass formulations share the initial displacement and zero
        # velocity, but their initial accelerations differ.
        c0 = consistent.steps[0]
        l0 = lumped.steps[0]
        self.assertTrue(c0.displacements == l0.displacements)
        self.assertTrue(c0.velocities == l0.velocities)
        self.assertTrue(c0.accelerations != l0.accelerations)
        max_a = max(
            abs(value)
            for result in (consistent, lumped)
            for row in result.steps[0].accelerations
            for value in row)
        diff = max(
            abs(a - b)
            for row_a, row_b in zip(c0.accelerations, l0.accelerations)
            for a, b in zip(row_a, row_b))
        self.assertLess(diff, max_a)

    def test_strict_json_serialisation(self):
        mesh, fixed = _axial_bar(1)
        result = catory.solve_transient_3d(
            mesh,
            young_Pa=E,
            poisson=0.25,
            density_kg_m3=RHO,
            fixed_dofs=fixed,
            dt_s=1.0e-6,
            n_steps=2,
            rayleigh_alpha=1.0,
            rayleigh_beta=1.0e-12,
        )
        payload = result.to_dict()
        encoded = json.dumps(payload, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["dt_s"], 1.0e-6)
        self.assertEqual(decoded["n_nodes"], len(mesh.points))
        self.assertEqual(decoded["n_elements"], len(mesh.cells))
        self.assertEqual(decoded["n_free_dofs"], result.n_free_dofs)
        self.assertEqual(decoded["mass_formulation"], "consistent")
        self.assertEqual(decoded["rayleigh_alpha"], 1.0)
        self.assertEqual(decoded["rayleigh_beta"], 1.0e-12)
        self.assertEqual(decoded["total_mass_kg"], result.total_mass_kg)
        self.assertEqual(len(decoded["steps"]), 3)
        self.assertEqual(
            set(decoded["steps"][0]),
            {
                "step", "time_s", "displacements", "velocities",
                "accelerations", "kinetic_energy_J", "strain_energy_J",
                "total_energy_J", "max_displacement_m", "relative_residual",
            },
        )
        self.assertEqual(len(decoded["steps"][0]["displacements"]), len(mesh.points))
        self.assertEqual(len(decoded["steps"][0]["displacements"][0]), 3)


class Refusals(unittest.TestCase):
    def setUp(self):
        self.mesh, self.fixed = _axial_bar(1)
        self.base = dict(
            young_Pa=E,
            poisson=0.0,
            density_kg_m3=RHO,
            fixed_dofs=self.fixed,
            dt_s=1.0e-6,
            n_steps=2,
        )

    def assert_refused(self, **overrides):
        arguments = dict(self.base)
        arguments.update(overrides)
        with self.assertRaises(catory.ModelError):
            catory.solve_transient_3d(self.mesh, **arguments)

    def test_scalar_guards(self):
        for key in ("young_Pa", "poisson", "density_kg_m3", "dt_s",
                    "rayleigh_alpha", "rayleigh_beta", "beta", "gamma"):
            for value in (float("nan"), float("inf"), float("-inf"),
                          True, "1", 10 ** 5000):
                with self.subTest(key=key, value_type=type(value).__name__):
                    self.assert_refused(**{key: value})
        self.assert_refused(young_Pa=0.0)
        self.assert_refused(young_Pa=-1.0)
        self.assert_refused(density_kg_m3=0.0)
        self.assert_refused(density_kg_m3=-1.0)
        self.assert_refused(poisson=-1.0)
        self.assert_refused(poisson=0.5)
        self.assert_refused(poisson=math.nextafter(0.5, 0.0))
        self.assert_refused(poisson=math.nextafter(-1.0, 0.0))
        self.assert_refused(dt_s=0.0)
        self.assert_refused(dt_s=-1.0)
        self.assert_refused(rayleigh_alpha=-1.0)
        self.assert_refused(rayleigh_beta=-1.0)
        self.assert_refused(beta=0.0)
        self.assert_refused(beta=-0.25)
        self.assert_refused(gamma=0.5 - 1.0e-6)

    def test_step_and_mesh_guards(self):
        self.assert_refused(n_steps=0)
        self.assert_refused(n_steps=True)
        self.assert_refused(n_steps=10 ** 5000)
        self.assert_refused(n_steps=1.5)
        with self.assertRaises(catory.ModelError) as caught:
            catory.solve_transient_3d(self.mesh, **{
                **self.base, "n_steps": 10 ** 5000})
        self.assertLess(len(str(caught.exception)), 120)
        with self.assertRaises(catory.ModelError):
            catory.solve_transient_3d(
                catory.rectangle(1.0, 1.0, 1, 1),
                young_Pa=E, poisson=0.0, density_kg_m3=RHO,
                dt_s=1.0e-6, n_steps=1)
        # A negative oriented tetrahedron has a non-positive volume.
        flip = catory.Mesh(
            [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0),
             (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)],
            [(0, 1, 2, 3)])
        with self.assertRaises(catory.ModelError):
            catory.solve_transient_3d(
                flip, young_Pa=E, poisson=0.0, density_kg_m3=RHO,
                dt_s=1.0e-6, n_steps=1)

    def test_dof_and_constraint_guards(self):
        # Every degree of freedom fixed.
        all_nodes = range(len(self.mesh.points))
        all_fixed = [(node, axis) for node in all_nodes for axis in "xyz"]
        self.assert_refused(fixed_dofs=all_fixed)
        # More than 240 free DOFs.
        large = catory.box(1.0, 1.0, 1.0, 4, 4, 4)
        with self.assertRaises(catory.ModelError):
            catory.solve_transient_3d(
                large, young_Pa=E, poisson=0.0, density_kg_m3=RHO,
                dt_s=1.0e-6, n_steps=1)
        # Non-zero prescribed fixed displacement.
        assert self.base["fixed_dofs"]
        self.assert_refused(fixed_dofs={(self.fixed[0][0], "y"): 1.0e-3})
        self.assert_refused(fixed_dofs={(self.fixed[0][0], "y"): 10 ** 5000})
        # Non-zero initial displacement or velocity on a fixed DOF.
        self.assert_refused(
            initial_displacements={(self.fixed[0][0], "y"): 1.0e-4})
        self.assert_refused(
            initial_velocities={(self.fixed[0][0], "y"): 1.0e-4})
        # Invalid axis and invalid node index.
        self.assert_refused(fixed_dofs=[(0, "w")])
        self.assert_refused(fixed_dofs=[(999, "x")])
        self.assert_refused(fixed_dofs=[(10 ** 5000, "x")])

    def test_force_and_mass_guards(self):
        self.assert_refused(mass_formulation="diagonal")
        self.assert_refused(mass_formulation=1)
        self.assert_refused(nodal_forces={(0, "x"): float("nan")})
        self.assert_refused(nodal_forces={(0, "x"): 10 ** 5000})
        self.assert_refused(nodal_forces=lambda time: [(0, "x")])
        self.assert_refused(nodal_forces=lambda time: None)
        self.assert_refused(nodal_forces="not-a-mapping")
        # total_mass_kg overflow through density * volume: each element mass
        # stays finite while the total exceeds the f64 range.
        heavy = catory.box(10.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaises(catory.ModelError):
            catory.solve_transient_3d(
                heavy,
                young_Pa=E,
                poisson=0.0,
                density_kg_m3=1.0e308,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")],
                dt_s=1.0e-6,
                n_steps=1,
            )

    def test_tiny_young_residual_and_matvec_overflow_refused(self):
        tet = catory.Mesh(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            [(0, 1, 2, 3)],
        )
        fixed = [(n, ax) for n in range(4) for ax in ("x", "y", "z")
                 if (n, ax) != (1, "x")]
        with self.assertRaises(catory.SolveFailed):
            catory.solve_transient_3d(
                tet, young_Pa=1e-170, poisson=0.0, density_kg_m3=60.0,
                fixed_dofs=fixed, dt_s=1.0, n_steps=1,
                initial_displacements={(1, "x"): 1.0},
            )
        cube = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        fixed_cube = [(0, "x"), (0, "y"), (0, "z")]
        init_huge = {(n, "x"): 1e308 for n in range(1, len(cube.points))}
        with self.assertRaises(catory.SolveFailed):
            catory.solve_transient_3d(
                cube, young_Pa=1e11, poisson=0.25, density_kg_m3=7850.0,
                fixed_dofs=fixed_cube, dt_s=1e-3, n_steps=1,
                initial_displacements=init_huge,
            )


if __name__ == "__main__":
    unittest.main()
