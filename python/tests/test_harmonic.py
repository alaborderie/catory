"""2D T3 and 3D T4 harmonic response: analytical checks and refusals."""

import dataclasses
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.harmonic import solve_harmonic_2d, solve_harmonic_3d  # noqa: E402
from catory.modal import solve_modal_2d  # noqa: E402
from catory.modal3d import solve_modal_3d  # noqa: E402


def clamp_xmin(mesh):
    return [(node, axis) for node, (x, _) in enumerate(mesh.points)
            if abs(x) <= 1e-15 for axis in ("x", "y")]


def bar_fixed_2d(mesh):
    fixed = [(node, "y") for node in range(len(mesh.points))]
    fixed += [(node, "x") for node, (x, _) in enumerate(mesh.points)
              if abs(x) <= 1e-15]
    return fixed


def bar_fixed_3d(mesh):
    fixed = []
    for node, (x, _y, _z) in enumerate(mesh.points):
        fixed.append((node, "y"))
        fixed.append((node, "z"))
        if abs(x) <= 1e-15:
            fixed.append((node, "x"))
    return fixed


def tip_nodes_2d(mesh):
    return [node for node, (x, _y) in enumerate(mesh.points)
            if abs(x - 1.0) <= 1e-12]


def tip_nodes_3d(mesh):
    return [node for node, (x, _y, _z) in enumerate(mesh.points)
            if abs(x - 1.0) <= 1e-12]


def reference_matrices_2d(mesh, young, poisson, density, thickness,
                          plane_strain, fixed, formulation):
    """Independent T3 K_ff and M_ff assembly used by the checks."""
    free = {}
    fixed_set = set()
    for entry in fixed:
        node, axis = entry
        if isinstance(axis, str):
            axis = "xy".index(axis)
        fixed_set.add((node, axis))
    for node in range(len(mesh.points)):
        for axis in range(2):
            if (node, axis) not in fixed_set:
                free[(node, axis)] = len(free)
    n = len(free)
    K = [[0.0] * n for _ in range(n)]
    M = [[0.0] * n for _ in range(n)]
    if plane_strain:
        factor = young / ((1 + poisson) * (1 - 2 * poisson))
        D = ((factor * (1 - poisson), factor * poisson, 0.0),
             (factor * poisson, factor * (1 - poisson), 0.0),
             (0.0, 0.0, factor * (1 - 2 * poisson) / 2))
    else:
        factor = young / (1 - poisson * poisson)
        D = ((factor, factor * poisson, 0.0),
             (factor * poisson, factor, 0.0),
             (0.0, 0.0, factor * (1 - poisson) / 2))
    for cell in mesh.cells:
        (x1, y1), (x2, y2), (x3, y3) = [mesh.points[n] for n in cell]
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = area2 / 2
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
            if dofs[i] < 0:
                continue
            for j in range(6):
                if dofs[j] < 0:
                    continue
                K[dofs[i]][dofs[j]] += thickness * area * sum(
                    B[r][i] * DB[r][j] for r in range(3))
        mass = density * thickness * area
        if formulation == "consistent":
            for a in range(3):
                for bb in range(3):
                    value = mass * (2 if a == bb else 1) / 12
                    for axis in range(2):
                        i = free.get((cell[a], axis), -1)
                        j = free.get((cell[bb], axis), -1)
                        if i >= 0 and j >= 0:
                            M[i][j] += value
        else:
            for i in range(6):
                index = dofs[i]
                if index >= 0:
                    M[index][index] += mass / 3
    return K, M, free, n


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def reference_matrices_3d(mesh, young, poisson, density, fixed, formulation):
    """Independent T4 K_ff and M_ff assembly used by the checks."""
    fixed_set = set()
    for node, axis in fixed:
        if isinstance(axis, str):
            axis = "xyz".index(axis)
        fixed_set.add((node, axis))
    free = {}
    for node in range(len(mesh.points)):
        for axis in range(3):
            if (node, axis) not in fixed_set:
                free[(node, axis)] = len(free)
    n = len(free)
    K = [[0.0] * n for _ in range(n)]
    M = [[0.0] * n for _ in range(n)]
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    D = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            D[i][j] = lam + (2 * mu if i == j else 0.0)
    for i in range(3, 6):
        D[i][i] = mu
    for cell in mesh.cells:
        coords = [mesh.points[node] for node in cell]
        p0 = coords[0]
        e1 = tuple(coords[1][a] - p0[a] for a in range(3))
        e2 = tuple(coords[2][a] - p0[a] for a in range(3))
        e3 = tuple(coords[3][a] - p0[a] for a in range(3))
        determinant = _dot3(e1, _cross(e2, e3))
        volume = abs(determinant) / 6.0
        g = [None] * 4
        g[1] = tuple(v / determinant for v in _cross(e2, e3))
        g[2] = tuple(v / determinant for v in _cross(e3, e1))
        g[3] = tuple(v / determinant for v in _cross(e1, e2))
        g[0] = tuple(-sum(g[i][a] for i in (1, 2, 3)) for a in range(3))
        B = [[0.0] * 12 for _ in range(6)]
        for i in range(4):
            B[0][3 * i] = g[i][0]
            B[1][3 * i + 1] = g[i][1]
            B[2][3 * i + 2] = g[i][2]
            B[3][3 * i] = g[i][1]
            B[3][3 * i + 1] = g[i][0]
            B[4][3 * i + 1] = g[i][2]
            B[4][3 * i + 2] = g[i][1]
            B[5][3 * i + 2] = g[i][0]
            B[5][3 * i] = g[i][2]
        DB = [[sum(D[r][k] * B[k][col] for k in range(6))
               for col in range(12)] for r in range(6)]
        dofs = [free.get((cell[i // 3], i % 3), -1) for i in range(12)]
        for i in range(12):
            if dofs[i] < 0:
                continue
            for j in range(12):
                if dofs[j] < 0:
                    continue
                K[dofs[i]][dofs[j]] += volume * sum(
                    B[r][i] * DB[r][j] for r in range(6))
        mass = density * volume
        if formulation == "consistent":
            for a in range(4):
                for b in range(4):
                    value = mass * (2 if a == b else 1) / 20
                    for axis in range(3):
                        i = free.get((cell[a], axis), -1)
                        j = free.get((cell[b], axis), -1)
                        if i >= 0 and j >= 0:
                            M[i][j] += value
        else:
            for i in range(12):
                index = dofs[i]
                if index >= 0:
                    M[index][index] += mass / 4
    return K, M, free, n


def solve_real_system(matrix, vector):
    """Small dense partial-pivot Gaussian elimination for reference static."""
    n = len(vector)
    A = [list(row) + [vector[i]] for i, row in enumerate(matrix)]
    for k in range(n):
        pivot_row = max(range(k, n), key=lambda i: abs(A[i][k]))
        if A[pivot_row][k] == 0.0:
            raise AssertionError("reference matrix is singular")
        A[k], A[pivot_row] = A[pivot_row], A[k]
        pivot = A[k][k]
        for i in range(k + 1, n):
            factor = A[i][k] / pivot
            for j in range(k, n + 1):
                A[i][j] -= factor * A[k][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        value = A[i][n] - sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = value / A[i][i]
    return x


def free_vector(step, free, dim):
    values = [0.0] * (dim * len(step.displacements_real))
    for node, row in enumerate(step.displacements_real):
        for axis in range(dim):
            values[dim * node + axis] = row[axis]
    return [values[dim * node + axis]
            for node in range(len(step.displacements_real))
            for axis in range(dim) if (node, axis) in free]


def build_sdof_2d():
    """A T3 mesh with exactly one free DOF (tip x displacement)."""
    mesh = catory.rectangle(1.0, 0.1, 2, 1)
    tip = tip_nodes_2d(mesh)[0]
    fixed = [(node, axis) for node in range(len(mesh.points))
             for axis in ("x", "y") if (node, axis) != (tip, "x")]
    young, poisson, density, thickness = 100e9, 0.25, 2700.0, 0.02
    K, M, free, n = reference_matrices_2d(
        mesh, young, poisson, density, thickness, False, fixed, "consistent")
    assert n == 1
    return mesh, tip, fixed, K[0][0], M[0][0]


class AnalyticalOscillator(unittest.TestCase):
    def test_sdof_rayleigh_and_structural_frf(self):
        mesh, tip, fixed, k, m = build_sdof_2d()
        omega_n = math.sqrt(k / m)
        fn = omega_n / (2 * math.pi)
        force_value = 3.5
        force = {(tip, "x"): force_value}
        frequencies = [0.0, 0.5 * fn, fn, 2.0 * fn]
        cases = [
            dict(rayleigh_alpha=0.5),
            dict(rayleigh_beta=1e-3),
            dict(structural_damping=0.02),
            dict(rayleigh_alpha=0.1, rayleigh_beta=1e-4,
                 structural_damping=0.005),
        ]
        for damping in cases:
            with self.subTest(**damping):
                result = solve_harmonic_2d(
                    mesh, young_Pa=100e9, poisson=0.25,
                    density_kg_m3=2700.0, thickness_m=0.02,
                    fixed_dofs=fixed, nodal_forces_real=force,
                    frequencies_Hz=frequencies, **damping)
                self.assertEqual(result.dim, 2)
                self.assertEqual(result.n_free_dofs, 1)
                self.assertAlmostEqual(result.total_mass_kg,
                                       2700.0 * 0.02 * 0.1, places=12)
                for step in result.steps:
                    omega = 2.0 * math.pi * step.frequency_Hz
                    if step.frequency_Hz == 0.0:
                        expected = complex(force_value / k, 0.0)
                    else:
                        c = (damping.get("rayleigh_alpha", 0.0) * m
                             + damping.get("rayleigh_beta", 0.0) * k)
                        eta = damping.get("structural_damping", 0.0)
                        expected = force_value / (
                            k - m * omega * omega
                            + 1j * (omega * c + eta * k))
                    actual = complex(
                        step.displacements_real[tip][0],
                        step.displacements_imag[tip][0])
                    scale = max(abs(expected), 1e-300)
                    self.assertLess(abs(actual - expected) / scale, 1e-9)
                    self.assertLess(step.relative_residual, 1e-10)
                    self.assertAlmostEqual(
                        step.amplitudes_m[tip], abs(actual), places=15)
                    self.assertAlmostEqual(
                        step.max_amplitude_m,
                        max(step.amplitudes_m), places=15)

    def test_sdof_phase_minus_90_at_resonance_and_minus_180_above(self):
        mesh, tip, fixed, k, m = build_sdof_2d()
        omega_n = math.sqrt(k / m)
        fn = omega_n / (2 * math.pi)
        result = solve_harmonic_2d(
            mesh, young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            thickness_m=0.02, fixed_dofs=fixed,
            nodal_forces_real={(tip, "x"): 1.0},
            frequencies_Hz=[fn, 2.0 * fn], rayleigh_beta=1e-9)
        resonance, above = result.steps
        at_res = complex(resonance.displacements_real[tip][0],
                         resonance.displacements_imag[tip][0])
        self.assertLess(abs(math.degrees(math.atan2(
            at_res.imag, at_res.real)) + 90.0), 1e-4)
        above_phase = math.degrees(math.atan2(
            above.displacements_imag[tip][0],
            above.displacements_real[tip][0]))
        self.assertGreater(above_phase, -180.0)
        self.assertLess(abs(above_phase + 180.0), 0.05)
        self.assertGreater(abs(at_res), 10.0 * abs(complex(
            above.displacements_real[tip][0],
            above.displacements_imag[tip][0])))

    def test_bar_2d_resonance_peak_at_modal_frequency(self):
        mesh = catory.rectangle(1.0, 0.01, 10, 1)
        fixed = bar_fixed_2d(mesh)
        tips = tip_nodes_2d(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        modal = solve_modal_2d(
            mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
            thickness_m=1.0, fixed_dofs=fixed, n_modes=1)
        f1 = modal.modes[0].frequency_hz
        result = solve_harmonic_2d(
            mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
            thickness_m=1.0, fixed_dofs=fixed, nodal_forces_real=force,
            frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
            structural_damping=0.05)
        static, below, peak, above = result.steps
        self.assertEqual(static.frequency_Hz, 0.0)
        max_imag = max(abs(value) for row in static.displacements_imag
                       for value in row)
        self.assertEqual(max_imag, 0.0)
        self.assertGreater(peak.max_amplitude_m, below.max_amplitude_m)
        self.assertGreater(peak.max_amplitude_m, above.max_amplitude_m)
        tip_displacement = complex(
            peak.displacements_real[tips[0]][0],
            peak.displacements_imag[tips[0]][0])
        phase = math.degrees(math.atan2(tip_displacement.imag,
                                        tip_displacement.real))
        self.assertGreater(phase, -100.0)
        self.assertLess(phase, -80.0)
        for step in result.steps:
            self.assertLess(step.relative_residual, 1e-10)

    def test_bar_3d_resonance_peak_at_modal_frequency(self):
        mesh = catory.box(1.0, 0.1, 0.1, 4, 1, 1)
        fixed = bar_fixed_3d(mesh)
        tips = tip_nodes_3d(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        modal = solve_modal_3d(
            mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
            fixed_dofs=fixed, n_modes=1)
        f1 = modal.modes[0].frequency_hz
        result = solve_harmonic_3d(
            mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
            fixed_dofs=fixed, nodal_forces_real=force,
            frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
            structural_damping=0.05)
        static, below, peak, above = result.steps
        self.assertEqual(result.dim, 3)
        self.assertGreater(peak.max_amplitude_m, below.max_amplitude_m)
        self.assertGreater(peak.max_amplitude_m, above.max_amplitude_m)
        tip_displacement = complex(
            peak.displacements_real[tips[0]][0],
            peak.displacements_imag[tips[0]][0])
        phase = math.degrees(math.atan2(tip_displacement.imag,
                                        tip_displacement.real))
        self.assertGreater(phase, -100.0)
        self.assertLess(phase, -80.0)
        above_displacement = complex(
            above.displacements_real[tips[0]][0],
            above.displacements_imag[tips[0]][0])
        above_phase = math.degrees(math.atan2(
            above_displacement.imag, above_displacement.real))
        self.assertLess(abs(above_phase + 180.0), 10.0)
        self.assertLess(static.max_amplitude_m, 1e-3)
        for step in result.steps:
            self.assertLess(step.relative_residual, 1e-10)
            self.assertEqual(len(step.amplitudes_m), len(mesh.points))


class StaticAndLinearAlgebra(unittest.TestCase):
    def test_static_limit_matches_reference_2d(self):
        mesh = catory.rectangle(1.0, 0.1, 3, 2)
        fixed = clamp_xmin(mesh)
        E, nu, rho, thickness = 120e9, 0.27, 3000.0, 0.01
        force = {(len(mesh.points) - 1, "x"): 2.0,
                 (len(mesh.points) - 1, "y"): -0.5}
        result = solve_harmonic_2d(
            mesh, young_Pa=E, poisson=nu, density_kg_m3=rho,
            thickness_m=thickness, fixed_dofs=fixed,
            nodal_forces_real=force, frequencies_Hz=[0.0],
            rayleigh_alpha=0.3, rayleigh_beta=1e-4,
            structural_damping=0.05)
        step = result.steps[0]
        K, _M, free, n = reference_matrices_2d(
            mesh, E, nu, rho, thickness, False, fixed, "consistent")
        rhs = [0.0] * n
        for node, axis in force:
            index = axis if isinstance(axis, int) else "xy".index(axis)
            rhs[free[(node, index)]] += force[(node, axis)]
        expected = solve_real_system(K, rhs)
        actual = free_vector(step, free, 2)
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=13)
        for row in step.displacements_imag:
            for value in row:
                self.assertEqual(value, 0.0)
        self.assertAlmostEqual(result.total_mass_kg,
                               rho * thickness * 0.1, places=12)
        self.assertEqual(result.mass_formulation, "consistent")
        self.assertEqual(result.structural_damping, 0.05)

    def test_static_limit_matches_reference_3d(self):
        mesh = catory.box(1.0, 0.3, 0.2, 2, 1, 1)
        fixed = [(node, axis)
                 for node, (_x, _y, z) in enumerate(mesh.points)
                 if abs(z) <= 1e-15 for axis in ("x", "y", "z")]
        E, nu, rho = 100e9, 0.25, 2700.0
        K, _M, free, n = reference_matrices_3d(
            mesh, E, nu, rho, fixed, "consistent")
        tip = max((node for node in range(len(mesh.points))
                   if (node, 0) in free),
                  key=lambda i: mesh.points[i][0])
        force = {(tip, "x"): 1.5, (tip, "z"): 0.25}
        result = solve_harmonic_3d(
            mesh, young_Pa=E, poisson=nu, density_kg_m3=rho,
            fixed_dofs=fixed, nodal_forces_real=force,
            frequencies_Hz=[0.0], rayleigh_alpha=0.1,
            structural_damping=0.02)
        step = result.steps[0]
        rhs = [0.0] * n
        for node, axis in force:
            index = axis if isinstance(axis, int) else "xyz".index(axis)
            rhs[free[(node, index)]] += force[(node, axis)]
        expected = solve_real_system(K, rhs)
        actual = free_vector(step, free, 3)
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=13)
        for row in step.displacements_imag:
            for value in row:
                self.assertEqual(value, 0.0)
        self.assertAlmostEqual(
            result.total_mass_kg, rho * 1.0 * 0.3 * 0.2, places=11)

    def test_complex_force_phase_rotation_linearity_and_lumped(self):
        mesh = catory.rectangle(1.0, 0.1, 3, 1)
        fixed = clamp_xmin(mesh)
        tip = tip_nodes_2d(mesh)[0]
        kwargs = dict(
            young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            thickness_m=0.02, fixed_dofs=fixed)
        base = solve_harmonic_2d(
            mesh, nodal_forces_real={(tip, "x"): 2.0},
            frequencies_Hz=[0.0, 400.0, 1200.0],
            structural_damping=0.02, **kwargs)
        shifted = solve_harmonic_2d(
            mesh, nodal_forces_real={},
            nodal_forces_imag={(tip, "x"): 2.0},
            frequencies_Hz=[0.0, 400.0, 1200.0],
            structural_damping=0.02, **kwargs)
        for a, b in zip(base.steps, shifted.steps):
            for node in range(len(mesh.points)):
                for axis in range(2):
                    self.assertAlmostEqual(
                        b.displacements_real[node][axis],
                        -a.displacements_imag[node][axis], places=14)
                    self.assertAlmostEqual(
                        b.displacements_imag[node][axis],
                        a.displacements_real[node][axis], places=14)
        doubled = solve_harmonic_2d(
            mesh, nodal_forces_real={(tip, "x"): 4.0},
            nodal_forces_imag={(tip, "x"): 1.0},
            frequencies_Hz=[0.0, 400.0],
            rayleigh_alpha=0.2, **kwargs)
        mixed = solve_harmonic_2d(
            mesh, nodal_forces_real={(tip, "x"): 2.0},
            nodal_forces_imag={(tip, "x"): 0.5},
            frequencies_Hz=[0.0, 400.0],
            rayleigh_alpha=0.2, **kwargs)
        for a, b in zip(mixed.steps, doubled.steps):
            self.assertAlmostEqual(
                b.max_amplitude_m, 2.0 * a.max_amplitude_m, places=12)
            for ra, rb, ia, ib in zip(
                    a.displacements_real, b.displacements_real,
                    a.displacements_imag, b.displacements_imag):
                for va, vb in zip(ra, rb):
                    self.assertAlmostEqual(vb, 2.0 * va, places=15)
                for va, vb in zip(ia, ib):
                    self.assertAlmostEqual(vb, 2.0 * va, places=15)
        lumped = solve_harmonic_2d(
            mesh, nodal_forces_real={(tip, "x"): 2.0},
            frequencies_Hz=[0.0, 400.0, 1200.0],
            structural_damping=0.02, mass_formulation="lumped", **kwargs)
        self.assertEqual(lumped.mass_formulation, "lumped")
        self.assertEqual(lumped.total_mass_kg, base.total_mass_kg)
        self.assertEqual(lumped.steps[0].displacements_real,
                         base.steps[0].displacements_real)
        self.assertNotAlmostEqual(lumped.steps[1].max_amplitude_m,
                                  base.steps[1].max_amplitude_m, places=12)
        for result in (base, shifted, lumped):
            for step in result.steps:
                self.assertLess(step.relative_residual, 1e-10)

    def test_json_strict_and_frozen(self):
        mesh = catory.rectangle(1.0, 0.1, 3, 1)
        fixed = clamp_xmin(mesh)
        result = solve_harmonic_2d(
            mesh, young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            thickness_m=0.02, fixed_dofs=fixed,
            nodal_forces_real={(tip_nodes_2d(mesh)[0], "x"): 1.0},
            nodal_forces_imag={(tip_nodes_2d(mesh)[0], "y"): 0.5},
            frequencies_Hz=[0.0, 250.0, 700.0],
            rayleigh_alpha=0.1, rayleigh_beta=1e-4,
            structural_damping=0.01)
        encoded = json.dumps(result.to_dict(), allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["dim"], 2)
        self.assertEqual(decoded["n_nodes"], len(mesh.points))
        self.assertEqual(decoded["n_elements"], len(mesh.cells))
        self.assertEqual(decoded["n_free_dofs"], result.n_free_dofs)
        self.assertEqual(decoded["mass_formulation"], "consistent")
        self.assertEqual(decoded["rayleigh_alpha"], 0.1)
        self.assertEqual(decoded["rayleigh_beta"], 1e-4)
        self.assertEqual(decoded["structural_damping"], 0.01)
        self.assertEqual(len(decoded["steps"]), 3)
        for original, step_json in zip(result.steps, decoded["steps"]):
            self.assertEqual(step_json["frequency_Hz"], original.frequency_Hz)
            self.assertEqual(step_json["omega_rad_s"], original.omega_rad_s)
            self.assertEqual(
                step_json["displacements_real"],
                [list(row) for row in original.displacements_real])
            self.assertEqual(
                step_json["displacements_imag"],
                [list(row) for row in original.displacements_imag])
            self.assertEqual(step_json["amplitudes_m"],
                             list(original.amplitudes_m))
            expected = tuple(
                math.hypot(*real, *imag)
                for real, imag in zip(original.displacements_real,
                                      original.displacements_imag))
            self.assertEqual(original.amplitudes_m, expected)
            self.assertEqual(original.max_amplitude_m, max(expected))
            self.assertLess(original.relative_residual, 1e-10)
        mesh3 = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        fixed3 = [(node, axis) for node, (_x, _y, z)
                  in enumerate(mesh3.points) if abs(z) <= 1e-15
                  for axis in range(3)]
        result3 = solve_harmonic_3d(
            mesh3, young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            fixed_dofs=fixed3,
            nodal_forces_real={(3, "x"): 1.0},
            frequencies_Hz=[100.0], structural_damping=0.02)
        encoded3 = json.dumps(result3.to_dict(), allow_nan=False)
        decoded3 = json.loads(encoded3)
        self.assertEqual(decoded3["dim"], 3)
        self.assertEqual(len(decoded3["steps"][0]["displacements_real"][0]), 3)
        self.assertEqual(len(result3.steps[0].amplitudes_m),
                         len(mesh3.points))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.dim = 3
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.steps[0].frequency_Hz = 1.0


class Refusals(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.rectangle(1.0, 0.1, 3, 1)
        self.fixed = clamp_xmin(self.mesh)
        self.tip = tip_nodes_2d(self.mesh)[0]
        self.base = dict(
            young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            thickness_m=0.02, fixed_dofs=self.fixed,
            nodal_forces_real={(self.tip, "x"): 1.0},
            frequencies_Hz=[0.0, 100.0])

    def test_invalid_parameters_2d(self):
        huge = 10 ** 5000
        cases = [
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", True), ("young_Pa", "1"), ("young_Pa", huge),
            ("young_Pa", -huge),
            ("poisson", -1.0), ("poisson", 0.5), ("poisson", float("nan")),
            ("poisson", False), ("poisson", huge), ("poisson", -huge),
            ("density_kg_m3", 0.0), ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")), ("density_kg_m3", True),
            ("density_kg_m3", huge),
            ("thickness_m", 0.0), ("thickness_m", -0.1),
            ("thickness_m", float("nan")), ("thickness_m", False),
            ("thickness_m", huge),
            ("mass_formulation", "rowsum"), ("mass_formulation", None),
            ("mass_formulation", 1), ("mass_formulation", huge),
            ("plane_strain", 1), ("plane_strain", "true"),
            ("plane_strain", huge),
            ("rayleigh_alpha", -1.0), ("rayleigh_alpha", float("nan")),
            ("rayleigh_alpha", float("inf")), ("rayleigh_alpha", True),
            ("rayleigh_alpha", huge), ("rayleigh_alpha", -huge),
            ("rayleigh_beta", -1e-9), ("rayleigh_beta", float("nan")),
            ("rayleigh_beta", huge), ("rayleigh_beta", -huge),
            ("structural_damping", -1.0),
            ("structural_damping", float("nan")),
            ("structural_damping", huge),
            ("frequencies_Hz", []), ("frequencies_Hz", [-1.0]),
            ("frequencies_Hz", [float("nan")]),
            ("frequencies_Hz", [float("inf")]),
            ("frequencies_Hz", [True]), ("frequencies_Hz", huge),
            ("frequencies_Hz", [huge]), ("frequencies_Hz", [-huge]),
            ("frequencies_Hz", list(range(501))),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=type(value).__name__):
                options = dict(self.base)
                options[name] = value
                with self.assertRaises(catory.ModelError) as caught:
                    solve_harmonic_2d(self.mesh, **options)
                self.assertLess(len(str(caught.exception)), 300)

    def test_invalid_mesh_dofs_and_forces_2d(self):
        options = dict(self.base)
        options["frequencies_Hz"] = [0.0]
        for bad_mesh in (
                catory.box(1, 1, 1, 1, 1, 1), "mesh",
                catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
                            [(0, 2, 1)])):
            with self.subTest(bad_mesh=type(bad_mesh).__name__):
                with self.assertRaises(catory.ModelError):
                    solve_harmonic_2d(bad_mesh, **options)
        huge = 10 ** 5000
        for bad_fixed in (
                [(0, "z")], [(99, "x")], [(True, "x")], [(0, 2)],
                [(0, True)], "xmin", [("bad",)], [huge], [(huge, "x")],
                {huge: 0.0}):
            with self.subTest(bad_fixed=type(bad_fixed).__name__):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_harmonic_2d(
                        self.mesh, **dict(options, fixed_dofs=bad_fixed))
                self.assertLess(len(str(caught.exception)), 300)
        for bad_value in (1e-4, float("nan"), huge, -huge):
            with self.assertRaises(catory.ModelError):
                solve_harmonic_2d(
                    self.mesh,
                    **dict(options, fixed_dofs={(0, "x"): bad_value}))
        for bad_force in (
                None, [], {"x": 1.0}, {(99, "x"): 1.0},
                {(0, "z"): 1.0}, {(0, "x"): float("nan")},
                {(0, "x"): float("inf")}, {(0, "x"): True},
                {(0, "x"): huge}, {huge: 1.0}):
            with self.subTest(bad_force=type(bad_force).__name__):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_harmonic_2d(
                        self.mesh,
                        **dict(options, nodal_forces_real=bad_force))
                self.assertLess(len(str(caught.exception)), 300)
        with self.assertRaises(catory.ModelError):
            solve_harmonic_2d(
                self.mesh,
                **dict(options, nodal_forces_imag="bad"))

    def test_mechanisms_dense_limits_and_poisson_limits(self):
        with self.assertRaisesRegex(
                catory.ModelError, "mechanism|rigid|definite"):
            solve_harmonic_2d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0,
                nodal_forces_real={(self.tip, "x"): 1.0},
                frequencies_Hz=[0.0])
        with self.assertRaisesRegex(
                catory.ModelError, "mechanism|rigid|definite"):
            solve_harmonic_2d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x"), (0, "y")],
                nodal_forces_real={(self.tip, "x"): 1.0},
                frequencies_Hz=[100.0])
        with self.assertRaisesRegex(
                catory.ModelError, "mechanism|rigid|definite"):
            solve_harmonic_2d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0,
                fixed_dofs=[(0, "x"), (0, "y")],
                nodal_forces_real={(self.tip, "x"): 1.0},
                frequencies_Hz=[0.0])
        mesh = catory.rectangle(1.0, 1.0, 11, 10)
        with self.assertRaisesRegex(catory.ModelError, "120"):
            solve_harmonic_2d(
                mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x"), (0, "y")],
                nodal_forces_real={(1, "x"): 1.0},
                frequencies_Hz=[0.0])
        for bad_nu in (math.nextafter(0.5, 0.0),
                       math.nextafter(-1.0, 0.0)):
            with self.subTest(nu=bad_nu):
                with self.assertRaisesRegex(
                        catory.ModelError, "singular limits"):
                    solve_harmonic_2d(
                        self.mesh,
                        **dict(self.base, poisson=bad_nu, plane_strain=True))
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            all_fixed = [(node, axis)
                         for node in range(len(self.mesh.points))
                         for axis in ("x", "y")]
            solve_harmonic_2d(
                self.mesh, **dict(self.base, fixed_dofs=all_fixed))

    def test_singular_undamped_resonance_2d_and_3d(self):
        mesh = catory.rectangle(1.0, 0.01, 10, 1)
        fixed = bar_fixed_2d(mesh)
        tips = tip_nodes_2d(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        modal = solve_modal_2d(
            mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
            thickness_m=1.0, fixed_dofs=fixed, n_modes=1)
        f1 = modal.modes[0].frequency_hz
        with self.assertRaises(catory.SolveFailed):
            solve_harmonic_2d(
                mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
                thickness_m=1.0, fixed_dofs=fixed, nodal_forces_real=force,
                frequencies_Hz=[f1])
        # A strictly positive damping makes the same frequency solvable.
        solved = solve_harmonic_2d(
            mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
            thickness_m=1.0, fixed_dofs=fixed, nodal_forces_real=force,
            frequencies_Hz=[f1], structural_damping=0.05)
        self.assertLess(solved.steps[0].relative_residual, 1e-10)

        mesh3 = catory.box(1.0, 0.1, 0.1, 4, 1, 1)
        fixed3 = bar_fixed_3d(mesh3)
        tips3 = tip_nodes_3d(mesh3)
        force3 = {(node, "x"): 1.0 / len(tips3) for node in tips3}
        modal3 = solve_modal_3d(
            mesh3, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
            fixed_dofs=fixed3, n_modes=1)
        f31 = modal3.modes[0].frequency_hz
        with self.assertRaises(catory.SolveFailed):
            solve_harmonic_3d(
                mesh3, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
                fixed_dofs=fixed3, nodal_forces_real=force3,
                frequencies_Hz=[f31])

    def test_3d_refusals_and_dense_limit(self):
        mesh = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        fixed = [(node, axis)
                 for node, (_x, _y, z) in enumerate(mesh.points)
                 if abs(z) <= 1e-15 for axis in range(3)]
        base = dict(
            young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            fixed_dofs=fixed, nodal_forces_real={(3, "x"): 1.0},
            frequencies_Hz=[0.0, 100.0])
        huge = 10 ** 5000
        cases = [
            ("young_Pa", huge), ("young_Pa", -huge),
            ("young_Pa", float("nan")), ("young_Pa", True),
            ("poisson", math.nextafter(0.5, 0.0)),
            ("poisson", math.nextafter(-1.0, 0.0)),
            ("poisson", float("inf")),
            ("density_kg_m3", 0.0), ("density_kg_m3", huge),
            ("mass_formulation", "rowsum"),
            ("mass_formulation", None),
            ("rayleigh_alpha", -1.0), ("rayleigh_alpha", huge),
            ("rayleigh_beta", -1.0), ("rayleigh_beta", -huge),
            ("structural_damping", -1e-12),
            ("structural_damping", huge),
            ("frequencies_Hz", []), ("frequencies_Hz", [-1.0]),
            ("frequencies_Hz", [float("nan")]),
            ("frequencies_Hz", [float("inf")]),
            ("frequencies_Hz", list(range(501))),
        ]
        for name, value in cases:
            with self.subTest(name=name):
                options = dict(base)
                options[name] = value
                with self.assertRaises(catory.ModelError) as caught:
                    solve_harmonic_3d(mesh, **options)
                self.assertLess(len(str(caught.exception)), 300)
        with self.assertRaises(catory.ModelError):
            solve_harmonic_3d(
                catory.rectangle(1.0, 0.1, 2, 1), **base)
        flattened = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        flattened.points[1] = flattened.points[0]
        with self.assertRaises(catory.ModelError):
            solve_harmonic_3d(flattened, **base)
        with self.assertRaisesRegex(catory.ModelError, "120"):
            solve_harmonic_3d(
                catory.box(1.0, 1.0, 1.0, 4, 4, 4),
                young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
                fixed_dofs=[(0, "x")], nodal_forces_real={},
                frequencies_Hz=[0.0])
        with self.assertRaisesRegex(
                catory.ModelError, "mechanism|rigid|definite"):
            solve_harmonic_3d(
                mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, nodal_forces_real={(3, "x"): 1.0},
                frequencies_Hz=[0.0])
        for bad_fixed in ([(0, "w")], [(99, "x")], [(True, "x")],
                          [(0, 3)], [(0, True)], "zmin", [huge]):
            with self.subTest(bad_fixed=type(bad_fixed).__name__):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_harmonic_3d(
                        mesh, **dict(base, fixed_dofs=bad_fixed))
                self.assertLess(len(str(caught.exception)), 300)

    def test_total_mass_overflow_2d_and_3d(self):
        mesh = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
             (1e150, 0.0), (1e150, 1e150), (0.0, 1e150)],
            [(0, 1, 2), (3, 4, 5)])
        fixed = [(0, "x"), (0, "y"), (1, "y"),
                 (3, "x"), (3, "y"), (4, "x"), (4, "y"),
                 (5, "x"), (5, "y")]
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_harmonic_2d(
                mesh, young_Pa=1.0, poisson=0.25,
                density_kg_m3=1e20, thickness_m=1.0,
                fixed_dofs=fixed, nodal_forces_real={},
                frequencies_Hz=[0.0])
        huge_rect = catory.rectangle(2e154, 1e154, 2, 1)
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_harmonic_2d(
                huge_rect, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, thickness_m=1.0,
                fixed_dofs=clamp_xmin(huge_rect),
                nodal_forces_real={}, frequencies_Hz=[0.0])
        heavy = catory.box(2.0, 1.0, 1.0, 1, 1, 1)
        fixed3 = [(node, axis)
                  for node, (_x, _y, z) in enumerate(heavy.points)
                  if abs(z) <= 1e-15 for axis in range(3)]
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_harmonic_3d(
                heavy, young_Pa=1.0, poisson=0.25,
                density_kg_m3=1e308, fixed_dofs=fixed3,
                nodal_forces_real={}, frequencies_Hz=[0.0])
        huge_mesh = catory.Mesh(
            [(0.0, 0.0, 0.0), (1e103, 0.0, 0.0),
             (0.0, 1e103, 0.0), (0.0, 0.0, 1e103),
             (0.0, 0.0, -1e103)],
            [(0, 1, 2, 3), (0, 1, 2, 4)])
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_harmonic_3d(
                huge_mesh, young_Pa=1.0, poisson=0.25,
                density_kg_m3=1.0,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")],
                nodal_forces_real={}, frequencies_Hz=[0.0])

    def test_maximum_frequency_count_accepted(self):
        mesh, tip, fixed, _k, _m = build_sdof_2d()
        result = solve_harmonic_2d(
            mesh, young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            thickness_m=0.02, fixed_dofs=fixed,
            nodal_forces_real={(tip, "x"): 1.0},
            frequencies_Hz=[0.0] * 500)
        self.assertEqual(len(result.steps), 500)
        for step in result.steps:
            self.assertEqual(step.relative_residual, 0.0)
        with self.assertRaisesRegex(catory.ModelError, "500"):
            solve_harmonic_2d(
                mesh, young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
                thickness_m=0.02, fixed_dofs=fixed,
                nodal_forces_real={(tip, "x"): 1.0},
                frequencies_Hz=[0.0] * 501)

    def test_astra_regressions_resonance_underflow_omega2_and_complex_overflow(self):
        mesh2 = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        p2 = dict(
            young_Pa=2.0, poisson=0.0, density_kg_m3=2.0,
            fixed_dofs=[(0, 0), (0, 1), (1, 1), (2, 0), (2, 1)])

        # 1a. Exact 2D undamped resonance must raise SolveFailed.
        with self.assertRaises(catory.SolveFailed):
            solve_harmonic_2d(
                mesh2, **p2,
                frequencies_Hz=[math.sqrt(6.0) / math.tau],
                nodal_forces_real={(1, 0): 1.0})

        # 1b. Exact 3D undamped resonance at modal frequency must raise SolveFailed.
        mesh3 = catory.Mesh(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            [(0, 1, 2, 3)])
        p3 = dict(
            young_Pa=6.0, poisson=0.0, density_kg_m3=1.0,
            fixed_dofs=[(i, a) for i in range(4) for a in range(3)
                        if (i, a) != (1, 0)])
        f_modal = catory.solve_modal_3d(mesh3, **p3, n_modes=1).modes[0].frequency_hz
        with self.assertRaises(catory.SolveFailed):
            solve_harmonic_3d(
                mesh3, **p3, frequencies_Hz=[f_modal],
                nodal_forces_real={(1, 0): 1.0})

        # 2. Subnormal load lost under huge stiffness must raise SolveFailed.
        with self.assertRaises(catory.SolveFailed):
            solve_harmonic_2d(
                mesh2, **(p2 | {"young_Pa": 1e307}),
                frequencies_Hz=[0.0],
                nodal_forces_real={(1, 0): 1e-310})

        # 3. Tiny omega with huge M must not underflow omega^2 before * M.
        step = solve_harmonic_2d(
            mesh2, **(p2 | {"young_Pa": 2e-40, "density_kg_m3": 1.2e302}),
            frequencies_Hz=[1e-170 / math.tau],
            nodal_forces_real={(1, 0): 1.0}).steps[0]
        self.assertTrue(
            math.isclose(step.displacements_real[1][0], -1.0e39 / 0.9, rel_tol=1e-12),
            f"got {step.displacements_real[1][0]}")
        self.assertLessEqual(step.relative_residual, 1e-10)

        # 4. Complex magnitude overflow must raise SolveFailed/ModelError, never OverflowError.
        with self.assertRaises((catory.SolveFailed, catory.ModelError)):
            solve_harmonic_2d(
                mesh2, **(p2 | {"young_Pa": 1e307, "structural_damping": 35.95}),
                frequencies_Hz=[1.0],
                nodal_forces_real={(1, 0): 1.0})
        with self.assertRaises((catory.SolveFailed, catory.ModelError)):
            solve_harmonic_2d(
                mesh2, **p2,
                frequencies_Hz=[0.0],
                nodal_forces_real={(1, 0): 1.5e308},
                nodal_forces_imag={(1, 0): 1.5e308})


if __name__ == "__main__":
    unittest.main()
