"""2D T3 transient dynamics: Newmark-beta analytical, algebra and refusals."""

from dataclasses import FrozenInstanceError
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.dynamics2d import (  # noqa: E402
    DynamicStep2D, TransientResult2D, solve_transient_2d)


def bar_fixed(mesh):
    fixed = [(node, "y") for node in range(len(mesh.points))]
    fixed += [(node, "x") for node, (x, _) in enumerate(mesh.points)
              if abs(x) <= 1e-15]
    return fixed


def clamp_xmin(mesh):
    return [(node, axis) for node, (x, _) in enumerate(mesh.points)
            if abs(x) <= 1e-15 for axis in ("x", "y")]


def sine_bar(mesh, length):
    return {(node, "x"): math.sin(math.pi * x / (2.0 * length))
            for node, (x, _) in enumerate(mesh.points)}


def xmax_nodes(mesh, length):
    return [node for node, (x, _) in enumerate(mesh.points)
            if abs(x - length) <= 1e-14]


def matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def dense_solve(matrix, rhs):
    n = len(rhs)
    a = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if a[pivot][col] == 0.0:
            raise AssertionError("singular dense reference matrix")
        a[col], a[pivot] = a[pivot], a[col]
        for row in range(col + 1, n):
            factor = a[row][col] / a[col][col]
            for index in range(col, n + 1):
                a[row][index] -= factor * a[col][index]
    x = [0.0] * n
    for row in range(n - 1, -1, -1):
        value = a[row][n] - sum(a[row][col] * x[col]
                                for col in range(row + 1, n))
        x[row] = value / a[row][row]
    return x


def reference_matrices(mesh, young, poisson, density, thickness,
                       plane_strain, fixed, formulation):
    """Independent small-mesh T3 K_ff and M_ff assembly."""
    fixed_set = {(node, axis if isinstance(axis, int) else "xy".index(axis))
                 for node, axis in fixed}
    free = {}
    for node in range(len(mesh.points)):
        for axis in range(2):
            if (node, axis) not in fixed_set:
                free[(node, axis)] = len(free)
    n = len(free)
    K = [[0.0] * n for _ in range(n)]
    M = [[0.0] * n for _ in range(n)]
    if plane_strain:
        factor = young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        D = ((factor * (1.0 - poisson), factor * poisson, 0.0),
             (factor * poisson, factor * (1.0 - poisson), 0.0),
             (0.0, 0.0, factor * (1.0 - 2.0 * poisson) / 2.0))
    else:
        factor = young / (1.0 - poisson * poisson)
        D = ((factor, factor * poisson, 0.0),
             (factor * poisson, factor, 0.0),
             (0.0, 0.0, factor * (1.0 - poisson) / 2.0))
    for cell in mesh.cells:
        (x1, y1), (x2, y2), (x3, y3) = [mesh.points[node] for node in cell]
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = 0.5 * area2
        b = [y2 - y3, y3 - y1, y1 - y2]
        c = [x3 - x2, x1 - x3, x2 - x1]
        B = [[0.0] * 6 for _ in range(3)]
        for i in range(3):
            B[0][2 * i] = b[i] / area2
            B[1][2 * i + 1] = c[i] / area2
            B[2][2 * i] = c[i] / area2
            B[2][2 * i + 1] = b[i] / area2
        DB = [[sum(D[r][k] * B[k][col] for k in range(3))
               for col in range(6)] for r in range(3)]
        dofs = [free.get((cell[i // 2], i % 2), -1) for i in range(6)]
        for i in range(6):
            for j in range(6):
                if dofs[i] < 0 or dofs[j] < 0:
                    continue
                K[dofs[i]][dofs[j]] += thickness * area * sum(
                    B[r][i] * DB[r][j] for r in range(3))
        mass = density * thickness * area
        if formulation == "consistent":
            for a in range(3):
                for b_index in range(3):
                    value = mass * (2.0 if a == b_index else 1.0) / 12.0
                    for axis in range(2):
                        i = free.get((cell[a], axis), -1)
                        j = free.get((cell[b_index], axis), -1)
                        if i >= 0 and j >= 0:
                            M[i][j] += value
        else:
            for i in range(6):
                index = dofs[i]
                if index >= 0:
                    M[index][index] += mass / 3.0
    return K, M, free, n


def full_field_rows(step, name):
    return getattr(step, name)


def result_free_vector(result, step, name, free):
    rows = full_field_rows(step, name)
    return [rows[node][axis] for node, axis in free]


class EnergyAndAlgebra(unittest.TestCase):
    L = 1.0
    E = 100e9
    rho = 2500.0
    h = 0.01
    thickness = 1.0

    def test_undamped_energy_conservation_50_steps(self):
        mesh = catory.rectangle(self.L, self.h, 12, 1)
        fixed = bar_fixed(mesh)
        initial = sine_bar(mesh, self.L)
        dt = 1.0e-5
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = solve_transient_2d(
                    mesh, young_Pa=self.E, poisson=0.0,
                    density_kg_m3=self.rho, thickness_m=self.thickness,
                    fixed_dofs=fixed, dt_s=dt, n_steps=50,
                    initial_displacements=initial,
                    mass_formulation=formulation)
                self.assertIsInstance(result, TransientResult2D)
                self.assertEqual(len(result.steps), 51)
                self.assertEqual(result.n_free_dofs, 24)
                self.assertEqual(result.dt_s, dt)
                self.assertEqual(
                    [step.step for step in result.steps], list(range(51)))
                initial_energy = result.steps[0].total_energy_J
                self.assertGreater(initial_energy, 0.0)
                for step in result.steps:
                    relative = abs(
                        step.total_energy_J - initial_energy) / initial_energy
                    self.assertLess(relative, 1e-11)
                    self.assertAlmostEqual(
                        step.total_energy_J,
                        step.kinetic_energy_J + step.strain_energy_J,
                        delta=1e-9 * initial_energy)
                    self.assertLess(step.relative_residual, 1e-11)
                    self.assertAlmostEqual(
                        step.time_s, step.step * dt, delta=1e-18)

    def test_rayleigh_damping_monotone_decay(self):
        mesh = catory.rectangle(self.L, self.h, 8, 1)
        fixed = bar_fixed(mesh)
        initial = sine_bar(mesh, self.L)
        c = math.sqrt(self.E / self.rho)
        omega1 = math.pi * c / (2.0 * self.L)
        dt = 1.0e-5
        cases = (
            {"rayleigh_alpha": 0.05 * omega1},
            {"rayleigh_beta": 0.05 / omega1},
            {"rayleigh_alpha": 0.03 * omega1,
             "rayleigh_beta": 0.03 / omega1},
        )
        for damping in cases:
            with self.subTest(damping=damping):
                result = solve_transient_2d(
                    mesh, young_Pa=self.E, poisson=0.0,
                    density_kg_m3=self.rho, thickness_m=self.thickness,
                    fixed_dofs=fixed, dt_s=dt, n_steps=50,
                    initial_displacements=initial, **damping)
                energies = [step.total_energy_J for step in result.steps]
                self.assertLess(energies[-1], energies[0])
                for previous, current in zip(energies, energies[1:]):
                    self.assertLess(current, previous)
                for step in result.steps:
                    self.assertLess(step.relative_residual, 1e-11)
                self.assertEqual(damping["rayleigh_alpha"]
                                 if "rayleigh_alpha" in damping else 0.0,
                                 result.rayleigh_alpha)
                self.assertEqual(damping["rayleigh_beta"]
                                 if "rayleigh_beta" in damping else 0.0,
                                 result.rayleigh_beta)

    def test_single_step_against_independent_newmark_reference(self):
        mesh = catory.rectangle(1.0, 0.2, 2, 1)
        fixed = clamp_xmin(mesh)
        E, nu, rho, thickness = 100e9, 0.3, 2700.0, 0.02
        alpha, beta_damp = 6000.0, 2.0e-6
        dt = 1e-5
        initial_u = {(2, "x"): 2e-6, (4, "y"): -1e-6}
        initial_v = {(5, "x"): 3e-3, (1, "y"): 1e-3}

        def force_at(time):
            return {(2, 0): 1200.0 * math.cos(5000.0 * time),
                    (5, 1): -300.0 * (1.0 + time / 1e-4)}

        result = solve_transient_2d(
            mesh, young_Pa=E, poisson=nu, density_kg_m3=rho,
            thickness_m=thickness, plane_strain=True, fixed_dofs=fixed,
            dt_s=dt, n_steps=2, initial_displacements=initial_u,
            initial_velocities=initial_v, nodal_forces=force_at,
            mass_formulation="consistent", rayleigh_alpha=alpha,
            rayleigh_beta=beta_damp, beta=0.25, gamma=0.5)
        K, M, free, n = reference_matrices(
            mesh, E, nu, rho, thickness, True, fixed, "consistent")
        self.assertEqual(result.n_free_dofs, n)
        self.assertTrue(result.plane_strain)
        C = [[alpha * M[i][j] + beta_damp * K[i][j]
              for j in range(n)] for i in range(n)]
        vector_u = [0.0] * (2 * result.n_nodes)
        vector_v = [0.0] * (2 * result.n_nodes)
        for (node, axis), value in initial_u.items():
            index = axis if isinstance(axis, int) else "xy".index(axis)
            vector_u[2 * node + index] = value
        for (node, axis), value in initial_v.items():
            index = axis if isinstance(axis, int) else "xy".index(axis)
            vector_v[2 * node + index] = value
        u = [vector_u[2 * node + axis] for node, axis in free]
        v = [vector_v[2 * node + axis] for node, axis in free]
        force_map = force_at(0.0)
        f = [force_map.get((node, axis), 0.0) for node, axis in free]
        ku = matvec(K, u)
        cv = matvec(C, v)
        a = dense_solve(M, [f[i] - cv[i] - ku[i] for i in range(n)])
        beta_n, gamma_n = 0.25, 0.5
        dt2 = dt * dt
        m_eff = 1.0 / (beta_n * dt2)
        c_eff = gamma_n / (beta_n * dt)
        K_eff = [[K[i][j] + c_eff * C[i][j] + m_eff * M[i][j]
                  for j in range(n)] for i in range(n)]

        def compare(step_index, u_ref, v_ref, a_ref):
            step = result.steps[step_index]
            self.assertEqual(step.step, step_index)
            self.assertAlmostEqual(step.time_s, step_index * dt, places=18)
            for name, reference in (
                    ("displacements", u_ref), ("velocities", v_ref),
                    ("accelerations", a_ref)):
                got = result_free_vector(result, step, name, free)
                scale = max(1.0, max(abs(x) for x in reference))
                for value, expected in zip(got, reference):
                    self.assertAlmostEqual(
                        value, expected, delta=1e-11 * scale)
            kinetic = 0.5 * dot(v_ref, matvec(M, v_ref))
            strain = 0.5 * dot(u_ref, matvec(K, u_ref))
            total = kinetic + strain
            scale_e = max(1.0, abs(total))
            self.assertLess(step.relative_residual, 1e-11)
            self.assertAlmostEqual(
                step.kinetic_energy_J, kinetic, delta=1e-11 * scale_e)
            self.assertAlmostEqual(
                step.strain_energy_J, strain, delta=1e-11 * scale_e)
            self.assertAlmostEqual(
                step.total_energy_J, total, delta=1e-11 * scale_e)
        # Initial state.
        compare(0, u, v, a)
        for step_index in range(1, 3):
            time_s = step_index * dt
            u_tilde = [u[i] + dt * v[i] + dt2 * (0.5 - beta_n) * a[i]
                       for i in range(n)]
            v_tilde = [v[i] + dt * (1.0 - gamma_n) * a[i]
                       for i in range(n)]
            force_map = force_at(time_s)
            f = [force_map.get((node, axis), 0.0) for node, axis in free]
            m_ut = matvec(M, u_tilde)
            c_arg = [c_eff * u_tilde[i] - v_tilde[i] for i in range(n)]
            c_term = matvec(C, c_arg)
            rhs = [f[i] + m_eff * m_ut[i] + c_term[i] for i in range(n)]
            u_new = dense_solve(K_eff, rhs)
            a_new = [(u_new[i] - u_tilde[i]) * m_eff for i in range(n)]
            v_new = [v_tilde[i] + gamma_n * dt * a_new[i]
                     for i in range(n)]
            compare(step_index, u_new, v_new, a_new)
            u, v, a = u_new, v_new, a_new

    def test_plane_strain_stiffer_than_plane_stress(self):
        mesh = catory.rectangle(1.0, 0.1, 4, 1)
        fixed = bar_fixed(mesh)
        initial = sine_bar(mesh, 1.0)
        common = dict(
            young_Pa=100e9, poisson=0.3, density_kg_m3=2500.0,
            fixed_dofs=fixed, dt_s=1e-5, n_steps=1,
            initial_displacements=initial)
        stress = solve_transient_2d(mesh, plane_strain=False, **common)
        strain = solve_transient_2d(mesh, plane_strain=True, **common)
        self.assertFalse(stress.plane_strain)
        self.assertTrue(strain.plane_strain)
        self.assertGreater(strain.steps[0].strain_energy_J,
                           stress.steps[0].strain_energy_J)


class BarAnalytical(unittest.TestCase):
    L = 1.0
    E = 100e9
    rho = 2500.0
    h = 0.01
    thickness = 1.0

    def test_fundamental_period_and_residual(self):
        nx = 24
        mesh = catory.rectangle(self.L, self.h, nx, 1)
        fixed = bar_fixed(mesh)
        initial = sine_bar(mesh, self.L)
        c = math.sqrt(self.E / self.rho)
        exact_period = 4.0 * self.L / c
        dt = exact_period / 160.0
        result = solve_transient_2d(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=fixed, dt_s=dt, n_steps=320,
            initial_displacements=initial)
        self.assertLess(
            max(step.relative_residual for step in result.steps), 1e-11)
        tip = xmax_nodes(mesh, self.L)[-1]
        times = [step.time_s for step in result.steps]
        values = [step.displacements[tip][0] for step in result.steps]
        crossings = []
        for i in range(len(values) - 1):
            if values[i] == 0.0 or values[i] * values[i + 1] < 0.0:
                fraction = -values[i] / (values[i + 1] - values[i])
                crossings.append(times[i] + fraction * dt)
        self.assertGreaterEqual(len(crossings), 3)
        period = 2.0 * (crossings[1] - crossings[0])
        self.assertLess(abs(period - exact_period) / exact_period, 0.01)
        self.assertLess(abs(period - exact_period) / exact_period, 1e-3)

    def test_force_step_static_and_dynamic_overshoot(self):
        mesh = catory.rectangle(self.L, self.h, 1, 1)
        fixed = bar_fixed(mesh)
        area = self.h * self.thickness
        force = 1000.0
        tip_nodes = xmax_nodes(mesh, self.L)
        forces = {(node, "x"): force / len(tip_nodes) for node in tip_nodes}
        u_stat = force * self.L / (self.E * area)
        omega = math.sqrt(3.0 * self.E / (self.rho * self.L * self.L))
        period = 2.0 * math.pi / omega
        dt = period / 100.0
        tip = tip_nodes[-1]

        undamped = solve_transient_2d(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=fixed, dt_s=dt, n_steps=200,
            nodal_forces=forces)
        displacements = [step.displacements[tip][0]
                         for step in undamped.steps]
        peak = max(displacements)
        self.assertGreater(peak, 1.98 * u_stat)
        self.assertLess(peak, 2.02 * u_stat)
        self.assertLess(
            max(step.relative_residual for step in undamped.steps), 1e-11)

        # Mass-proportional Rayleigh damping: zeta = alpha / (2 omega) = 1.
        damped = solve_transient_2d(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=fixed, dt_s=dt, n_steps=400,
            nodal_forces=forces, rayleigh_alpha=2.0 * omega)
        final = damped.steps[-1].displacements[tip][0]
        self.assertLess(abs(final - u_stat) / u_stat, 1e-4)
        self.assertLess(
            max(step.relative_residual for step in damped.steps), 1e-11)

        # Stiffness-proportional Rayleigh damping: zeta = beta omega / 2 = 1.
        damped_k = solve_transient_2d(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=fixed, dt_s=dt, n_steps=400,
            nodal_forces=forces, rayleigh_beta=2.0 / omega)
        final_k = damped_k.steps[-1].displacements[tip][0]
        self.assertLess(abs(final_k - u_stat) / u_stat, 1e-4)
        self.assertLess(
            max(step.relative_residual for step in damped_k.steps), 1e-10)

    def test_consistent_vs_lumped_coherence(self):
        mesh = catory.rectangle(self.L, self.h, 4, 1)
        fixed = bar_fixed(mesh)
        initial = sine_bar(mesh, self.L)
        area = self.L * self.h * self.thickness
        results = {}
        for formulation in ("consistent", "lumped"):
            results[formulation] = solve_transient_2d(
                mesh, young_Pa=self.E, poisson=0.0,
                density_kg_m3=self.rho, thickness_m=self.thickness,
                fixed_dofs=fixed, dt_s=1e-5, n_steps=40,
                initial_displacements=initial,
                mass_formulation=formulation)
            self.assertAlmostEqual(
                results[formulation].total_mass_kg,
                self.rho * area, delta=1e-9 * self.rho * area)
            self.assertLess(
                max(step.relative_residual
                    for step in results[formulation].steps), 1e-11)
        a = results["consistent"]
        b = results["lumped"]
        tip = xmax_nodes(mesh, self.L)[-1]
        self.assertNotEqual(
            [step.displacements[tip][0] for step in a.steps],
            [step.displacements[tip][0] for step in b.steps])
        for result in (a, b):
            e0 = result.steps[0].total_energy_J
            self.assertLess(
                max(abs(step.total_energy_J - e0) / e0
                    for step in result.steps), 1e-11)

    def test_step_convergence_damped_both_formulations(self):
        mesh = catory.rectangle(self.L, self.h, 4, 1)
        fixed = bar_fixed(mesh)
        area = self.h * self.thickness
        force = 1000.0
        tip_nodes = xmax_nodes(mesh, self.L)
        forces = {(node, "x"): force / len(tip_nodes) for node in tip_nodes}
        u_stat = force * self.L / (self.E * area)
        c = math.sqrt(self.E / self.rho)
        omega1 = math.pi * c / (2.0 * self.L)
        period = 2.0 * math.pi / omega1
        dt = period / 100.0
        tip = tip_nodes[-1]
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = solve_transient_2d(
                    mesh, young_Pa=self.E, poisson=0.0,
                    density_kg_m3=self.rho, thickness_m=self.thickness,
                    fixed_dofs=fixed, dt_s=dt, n_steps=800,
                    nodal_forces=forces, rayleigh_alpha=2.0 * omega1,
                    mass_formulation=formulation)
                final = result.steps[-1].displacements[tip][0]
                self.assertLess(abs(final - u_stat) / u_stat, 1e-3)


class ValidationAndSerialization(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.rectangle(1.0, 0.1, 3, 1)
        self.fixed = clamp_xmin(self.mesh)
        self.base = dict(
            young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            thickness_m=0.02, fixed_dofs=self.fixed,
            dt_s=1e-6, n_steps=2)

    def test_json_strict_result_fields_and_frozen_dataclasses(self):
        result = solve_transient_2d(
            self.mesh, nodal_forces={(2, "x"): 10.0}, **self.base)
        decoded = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        expected_result_keys = {
            "steps", "dt_s", "n_nodes", "n_elements", "n_free_dofs",
            "plane_strain", "mass_formulation", "rayleigh_alpha",
            "rayleigh_beta", "total_mass_kg",
        }
        self.assertEqual(set(decoded), expected_result_keys)
        expected_step_keys = {
            "step", "time_s", "displacements", "velocities",
            "accelerations", "kinetic_energy_J", "strain_energy_J",
            "total_energy_J", "max_displacement_m", "relative_residual",
        }
        self.assertEqual(len(decoded["steps"]), 3)
        for index, step in enumerate(result.steps):
            row = decoded["steps"][index]
            self.assertEqual(set(row), expected_step_keys)
            self.assertEqual(row["step"], index)
            self.assertEqual(row["displacements"],
                             [list(pair) for pair in step.displacements])
            self.assertEqual(row["velocities"],
                             [list(pair) for pair in step.velocities])
            self.assertEqual(row["accelerations"],
                             [list(pair) for pair in step.accelerations])
            self.assertEqual(row["kinetic_energy_J"], step.kinetic_energy_J)
            self.assertEqual(row["strain_energy_J"], step.strain_energy_J)
            self.assertEqual(row["total_energy_J"], step.total_energy_J)
            self.assertEqual(row["max_displacement_m"],
                             step.max_displacement_m)
            self.assertEqual(row["relative_residual"],
                             step.relative_residual)
        self.assertEqual(decoded["n_nodes"], len(self.mesh.points))
        self.assertEqual(decoded["n_elements"], len(self.mesh.cells))
        self.assertEqual(decoded["mass_formulation"], "consistent")
        self.assertTrue(all(
            isinstance(step, DynamicStep2D) for step in result.steps))
        with self.assertRaises(FrozenInstanceError):
            result.dt_s = 1.0
        with self.assertRaises(FrozenInstanceError):
            result.steps[0].time_s = 1.0
        self.assertIsInstance(result, TransientResult2D)

    def test_callable_forces_mapping_equivalence_and_read_only_mesh(self):
        points_before = list(self.mesh.points)
        cells_before = list(self.mesh.cells)
        bounds_before = {key: list(value)
                         for key, value in self.mesh.boundaries.items()}
        mapping = {(2, "x"): 50.0, (2, "y"): -20.0}
        times = []

        def callable_force(time):
            times.append(time)
            return mapping
        constant = solve_transient_2d(
            self.mesh, nodal_forces=mapping, **self.base)
        varying = solve_transient_2d(
            self.mesh, nodal_forces=callable_force, **self.base)
        self.assertEqual(times, [0.0, 1e-6, 2e-6])
        self.assertEqual(
            [step.displacements for step in constant.steps],
            [step.displacements for step in varying.steps])
        self.assertEqual(list(self.mesh.points), points_before)
        self.assertEqual(list(self.mesh.cells), cells_before)
        self.assertEqual(
            {key: list(value) for key, value in self.mesh.boundaries.items()},
            bounds_before)

        as_mapping = solve_transient_2d(
            self.mesh,
            **dict(self.base,
                   fixed_dofs={dof: 0.0 for dof in self.fixed}))
        as_sequence = solve_transient_2d(self.mesh, **self.base)
        self.assertEqual(
            [step.accelerations for step in as_mapping.steps],
            [step.accelerations for step in as_sequence.steps])

    def test_invalid_parameters(self):
        cases = [
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", False), ("young_Pa", "1"),
            ("poisson", -1.0), ("poisson", -1.5), ("poisson", 0.5),
            ("poisson", 1.0), ("poisson", float("nan")),
            ("poisson", False),
            ("density_kg_m3", 0.0), ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")), ("density_kg_m3", True),
            ("thickness_m", 0.0), ("thickness_m", -0.1),
            ("thickness_m", float("nan")), ("thickness_m", False),
            ("dt_s", 0.0), ("dt_s", -1e-6), ("dt_s", float("nan")),
            ("dt_s", float("inf")), ("dt_s", True), ("dt_s", 1e-200),
            ("n_steps", 0), ("n_steps", -1), ("n_steps", True),
            ("n_steps", 1.5), ("n_steps", float("nan")),
            ("rayleigh_alpha", -1.0), ("rayleigh_alpha", float("nan")),
            ("rayleigh_alpha", float("inf")), ("rayleigh_alpha", True),
            ("rayleigh_beta", -1.0), ("rayleigh_beta", float("nan")),
            ("rayleigh_beta", float("inf")), ("rayleigh_beta", False),
            ("beta", 0.0), ("beta", -0.1), ("beta", float("nan")),
            ("beta", float("inf")), ("beta", True),
            ("gamma", 0.49), ("gamma", -0.5), ("gamma", float("nan")),
            ("gamma", float("inf")), ("gamma", False),
            ("mass_formulation", "rowsum"), ("mass_formulation", None),
            ("mass_formulation", 1), ("plane_strain", 1),
            ("plane_strain", "true"),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                options = dict(self.base)
                options[name] = value
                with self.assertRaises(catory.ModelError):
                    solve_transient_2d(self.mesh, **options)

    def test_invalid_mesh_dofs_initial_and_forces(self):
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                catory.box(1, 1, 1, 1, 1, 1), **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d("mesh", **self.base)
        reversed_mesh = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 2, 1)])
        with self.assertRaisesRegex(catory.ModelError, "area"):
            solve_transient_2d(
                reversed_mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x"), (0, "y")],
                dt_s=1e-6, n_steps=1)
        for bad_fixed in (
            [(0, "z")], [(99, "x")], [(True, "x")], [(0, 2)],
            [(0, True)], "xmin", [("bad",)],
        ):
            with self.subTest(bad_fixed=bad_fixed):
                options = dict(self.base)
                options["fixed_dofs"] = bad_fixed
                with self.assertRaises(catory.ModelError):
                    solve_transient_2d(self.mesh, **options)
        options = dict(self.base)
        options["fixed_dofs"] = {(0, "x"): 1e-4}
        with self.assertRaisesRegex(catory.ModelError, "homogeneous"):
            solve_transient_2d(self.mesh, **options)
        options = dict(self.base)
        options["fixed_dofs"] = {(0, "x"): float("nan")}
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(self.mesh, **options)
        all_fixed = [(node, axis) for node in range(len(self.mesh.points))
                     for axis in ("x", "y")]
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_transient_2d(
                self.mesh, **dict(self.base, fixed_dofs=all_fixed))
        large = catory.rectangle(1.0, 1.0, 11, 10)
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_transient_2d(
                large, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x"), (0, "y")],
                dt_s=1e-6, n_steps=1)
        for bad_initial in (
            {(99, "x"): 1.0}, {(0, "z"): 1.0}, {(True, "x"): 1.0},
            "not-a-mapping",
        ):
            with self.subTest(bad_initial=bad_initial):
                with self.assertRaises(catory.ModelError):
                    solve_transient_2d(
                        self.mesh, initial_displacements=bad_initial,
                        **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, initial_velocities={(2, "x"): float("nan")},
                **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, initial_displacements={(0, "x"): 1e-6},
                **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, nodal_forces="bad", **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, nodal_forces={(99, "x"): 1.0}, **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, nodal_forces={(2, "x"): float("nan")},
                **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, nodal_forces=lambda time: None, **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, nodal_forces=lambda time: {(99, "x"): 1.0},
                **self.base)

    def test_total_mass_overflow_huge_int_and_singular_poisson_refused(self):
        huge_rect = catory.rectangle(2e154, 1e154, 2, 1)
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_transient_2d(
                huge_rect, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                thickness_m=1.0, fixed_dofs=bar_fixed(huge_rect),
                dt_s=1.0, n_steps=1)
        rect = catory.rectangle(2.0, 1.0, 2, 1)
        for form in ("consistent", "lumped"):
            with self.subTest(mass_formulation=form):
                with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
                    solve_transient_2d(
                        rect, young_Pa=1.0, poisson=0.3, density_kg_m3=1e308,
                        thickness_m=1.0, fixed_dofs=bar_fixed(rect),
                        dt_s=2.0, n_steps=1, mass_formulation=form)
        huge = 10**5000
        for key in ("young_Pa", "poisson", "density_kg_m3", "thickness_m",
                    "dt_s", "n_steps", "rayleigh_alpha", "rayleigh_beta",
                    "beta", "gamma", "plane_strain", "mass_formulation"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError):
                    solve_transient_2d(self.mesh, **dict(self.base, **{key: huge}))
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, nodal_forces=lambda t: {(2, "x"): huge},
                **self.base)
        with self.assertRaises(catory.ModelError):
            solve_transient_2d(
                self.mesh, nodal_forces=lambda t: {(huge, "x"): 1.0},
                **self.base)
        for kwargs in (
            dict(nodal_forces=lambda t: {(2, huge): 1.0}),
            dict(initial_displacements={(2, huge): 1.0}),
            dict(initial_velocities={(2, huge): 1.0}),
            dict(fixed_dofs=[(0, huge)]),
        ):
            with self.subTest(huge_axis=kwargs):
                with self.assertRaises(catory.ModelError):
                    solve_transient_2d(self.mesh, **dict(self.base, **kwargs))
        for bad_nu in (math.nextafter(0.5, 0.0), math.nextafter(-1.0, 0.0)):
            for ps in (False, True):
                with self.subTest(nu=bad_nu, plane_strain=ps):
                    with self.assertRaisesRegex(catory.ModelError, "singular limits"):
                        solve_transient_2d(
                            self.mesh, **dict(self.base, poisson=bad_nu, plane_strain=ps))


if __name__ == "__main__":
    unittest.main()
