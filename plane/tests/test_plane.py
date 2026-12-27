"""Tests of the built binary, standard library only.

Expected values come from closed-form solutions, or from a residual recomputed
here with a stiffness written independently of the solver (strain energy form).
Tolerances: the solver accepts a relative residual of 1e-8 and targets 1e-10;
the meshes here are small and well conditioned, so 1e-7 relative holds.
"""

import itertools
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("PLANE_BINARY", ROOT / "build" / "plane"))
REL = 1e-7


def run(text, options=()):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        return subprocess.run([str(BINARY), *options, str(path)],
                              capture_output=True, text=True, timeout=120)


def model_text(nodes, elements, fixes, forces, e=210e9, nu=0.3, t=0.01,
               expansion=None, temperatures=None, materials=None, alphas=None):
    """`nodes` [(x, y)], `elements` [(i, j, k)], `fixes` and `forces`
    {(node, axis): value}; indices from 0 here, from 1 in the file.
    `expansion` is (alpha, reference), `temperatures` is one value per node.
    `materials` maps an element index to (E, nu), `alphas` to alpha."""
    lines = [f"thickness {t!r}", f"material {e!r} {nu!r}"]
    if expansion is not None:
        lines.append(f"expansion {expansion[0]!r} {expansion[1]!r}")
    lines += [f"node {i + 1} {x!r} {y!r}" for i, (x, y) in enumerate(nodes)]
    lines += [f"element {i + 1} {a + 1} {b + 1} {c + 1}" for i, (a, b, c) in enumerate(elements)]
    lines += [f"material_element {i + 1} {value[0]!r} {value[1]!r}"
              for i, value in (materials or {}).items()]
    lines += [f"expansion_element {i + 1} {value!r}"
              for i, value in (alphas or {}).items()]
    if temperatures is not None:
        lines += [f"temperature {i + 1} {value!r}" for i, value in enumerate(temperatures)]
    lines += [f"fix {n + 1} {'xy'[a]} {v!r}" for (n, a), v in fixes.items()]
    lines += [f"force {n + 1} {'xy'[a]} {v!r}" for (n, a), v in forces.items()]
    return "\n".join(lines) + "\n"


def parse(output):
    nodes, elements, info = [], [], {}
    for line in output.splitlines():
        fields = line.split()
        if fields[0] == "node":
            assert int(fields[1]) == len(nodes) + 1
            nodes.append([float(v) for v in fields[2:]])  # x y ux uy rx ry
        elif fields[0] == "element":
            assert int(fields[1]) == len(elements) + 1
            elements.append([float(v) for v in fields[2:]])  # sxx syy sxy vm
        elif fields[1] == "solver":
            info["iterations"] = int(fields[5])
            info["residual"] = float(fields[7])
        elif fields[1] == "equilibrium":
            info["equilibrium"] = [float(fields[i]) for i in (3, 5, 7)]
    return nodes, elements, info


def internal_forces(nodes, elements, u, e, nu, t, materials=None):
    """K u, element by element, from the virtual work t*A*sigma:epsilon(N).
    `materials` optionally gives (E, nu) per element instead of the globals."""
    total = [0.0] * (2 * len(nodes))
    for index, tri in enumerate(elements):
        local_e, local_nu = materials[index] if materials is not None else (e, nu)
        (x1, y1), (x2, y2), (x3, y3) = (nodes[i] for i in tri)
        det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        grad = [((y2 - y3) / det, (x3 - x2) / det),
                ((y3 - y1) / det, (x1 - x3) / det),
                ((y1 - y2) / det, (x2 - x1) / det)]
        exx = sum(g[0] * u[2 * i] for g, i in zip(grad, tri))
        eyy = sum(g[1] * u[2 * i + 1] for g, i in zip(grad, tri))
        gxy = sum(g[1] * u[2 * i] + g[0] * u[2 * i + 1] for g, i in zip(grad, tri))
        sxx = local_e / (1 - local_nu * local_nu) * (exx + local_nu * eyy)
        syy = local_e / (1 - local_nu * local_nu) * (eyy + local_nu * exx)
        sxy = local_e / (2 * (1 + local_nu)) * gxy
        volume = t * abs(det) / 2
        for g, i in zip(grad, tri):
            total[2 * i] += volume * (g[0] * sxx + g[1] * sxy)
            total[2 * i + 1] += volume * (g[1] * syy + g[0] * sxy)
    return total


def grid(nx, ny, width, height, distort=0.0):
    nodes, elements = [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = width * i / nx, height * j / ny
            if 0 < i < nx and 0 < j < ny:
                x += distort * width / nx * math.sin(3 * i + j)
                y += distort * height / ny * math.cos(i + 2 * j)
            nodes.append((x, y))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            elements += [(a, b, c), (a, c, d)]
    return nodes, elements


class Base(unittest.TestCase):
    def solve(self, *args, **kwargs):
        result = run(model_text(*args, **kwargs))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return parse(result.stdout)

    def close(self, got, want, scale, tolerance=REL):
        self.assertLessEqual(abs(got - want), tolerance * scale, f"got {got!r}, want {want!r}")


class PatchTests(Base):
    E, NU, T = 70e9, 0.33, 0.002

    def patch(self, field, stress, nodes=None, elements=None):
        """Prescribes a linear field on the boundary of a distorted grid."""
        if nodes is None:
            nodes, elements = grid(4, 3, 2.0, 1.0, distort=0.25)
        width = max(x for x, _ in nodes)
        height = max(y for _, y in nodes)
        boundary = [n for n, (x, y) in enumerate(nodes)
                    if x in (0.0, width) or y in (0.0, height)]
        self.assertLess(len(boundary), len(nodes), "needs interior nodes")
        fixes = {(n, a): field(*nodes[n])[a] for n in boundary for a in (0, 1)}
        out, out_elements, info = self.solve(nodes, elements, fixes, {}, self.E, self.NU, self.T)
        size = max(abs(v) for x, y in nodes for v in field(x, y))
        for (x, y), row in zip(nodes, out):
            self.close(row[2], field(x, y)[0], size)
            self.close(row[3], field(x, y)[1], size)
        level = max(abs(s) for s in stress)
        for row in out_elements:
            for got, want in zip(row[:3], stress):
                self.close(got, want, level)
        interior = set(range(len(nodes))) - set(boundary)
        for n in interior:
            self.close(out[n][4], 0.0, level * self.T)
            self.close(out[n][5], 0.0, level * self.T)
        for value in info["equilibrium"]:
            self.close(value, 0.0, level * self.T)
        self.assertGreater(info["iterations"], 0)

    def law(self, exx, eyy, gxy):
        c = self.E / (1 - self.NU ** 2)
        return (c * (exx + self.NU * eyy), c * (eyy + self.NU * exx),
                self.E / (2 * (1 + self.NU)) * gxy)

    def test_general_linear_field(self):
        self.patch(lambda x, y: (1e-4 + 2e-3 * x + 5e-4 * y, -3e-4 - 7e-4 * x + 1e-3 * y),
                   self.law(2e-3, 1e-3, 5e-4 - 7e-4))

    def test_pure_shear(self):
        self.patch(lambda x, y: (1e-3 * y, 0.0), self.law(0.0, 0.0, 1e-3))

    def test_single_interior_node_off_centre(self):
        nodes = [(0, 0), (1, 0), (1, 1), (0, 1), (0.83, 0.21)]
        nodes = [(float(x), float(y)) for x, y in nodes]
        elements = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
        self.patch(lambda x, y: (1e-3 * x + 2e-3 * y, 3e-3 * x - 1e-3 * y),
                   self.law(1e-3, -1e-3, 5e-3), nodes, elements)


class LoadCases(Base):
    E, NU, T, W, H = 210e9, 0.3, 0.01, 2.0, 0.5

    def uniaxial(self, sigma, nx=6, ny=3):
        nodes, elements = grid(nx, ny, self.W, self.H, distort=0.2)
        left = [j * (nx + 1) for j in range(ny + 1)]
        right = [j * (nx + 1) + nx for j in range(ny + 1)]
        fixes = {(n, 0): 0.0 for n in left}
        fixes[(left[0], 1)] = 0.0
        segment = sigma * self.T * self.H / ny
        forces = {(n, 0): segment * (0.5 if n in (right[0], right[-1]) else 1.0) for n in right}
        return nodes, elements, fixes, forces

    def test_traction_and_poisson(self):
        for sigma in (100e6, -100e6):
            nodes, elements, fixes, forces = self.uniaxial(sigma)
            out, out_elements, info = self.solve(nodes, elements, fixes, forces, self.E, self.NU, self.T)
            strain = sigma / self.E
            for (x, y), row in zip(nodes, out):
                self.close(row[2], strain * x, abs(strain) * self.W)
                self.close(row[3], -self.NU * strain * y, abs(strain) * self.W)
            for sxx, syy, sxy, vm in out_elements:
                self.close(sxx, sigma, abs(sigma))
                self.close(syy, 0.0, abs(sigma))
                self.close(sxy, 0.0, abs(sigma))
                self.close(vm, abs(sigma), abs(sigma))
            total = sigma * self.T * self.H
            self.close(sum(row[4] for (n, a) in fixes if a == 0 for row in [out[n]]), -total, abs(total))
            self.assertLessEqual(info["residual"], 1e-8)

    def test_applied_shear(self):
        """Consistent boundary tractions of a uniform shear stress."""
        tau, nx, ny = 50e6, 5, 4
        nodes, elements = grid(nx, ny, self.W, self.H, distort=0.2)
        forces = {}

        def edge(a, b, traction):
            length = math.dist(nodes[a], nodes[b])
            for n in (a, b):
                for axis in (0, 1):
                    forces[(n, axis)] = forces.get((n, axis), 0.0) + traction[axis] * self.T * length / 2

        for i in range(nx):
            edge(i, i + 1, (-tau, 0.0))
            top = ny * (nx + 1) + i
            edge(top, top + 1, (tau, 0.0))
        for j in range(ny):
            left = j * (nx + 1)
            edge(left, left + nx + 1, (0.0, -tau))
            edge(left + nx, left + 2 * nx + 1, (0.0, tau))
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (nx, 1): 0.0}
        out, out_elements, _ = self.solve(nodes, elements, fixes, forces, self.E, self.NU, self.T)
        for sxx, syy, sxy, vm in out_elements:
            self.close(sxx, 0.0, tau)
            self.close(syy, 0.0, tau)
            self.close(sxy, tau, tau)
            self.close(vm, math.sqrt(3) * tau, tau)
        gamma = tau * 2 * (1 + self.NU) / self.E
        for (x, y), row in zip(nodes, out):
            self.close(row[2], gamma * y, gamma * self.W)
            self.close(row[3], 0.0, gamma * self.W)

    def test_cantilever_equilibrium_and_independent_residual(self):
        nx, ny = 24, 6
        nodes, elements = grid(nx, ny, self.W, self.H, distort=0.15)
        fixes = {(j * (nx + 1), a): 0.0 for j in range(ny + 1) for a in (0, 1)}
        tip = ny * (nx + 1) + nx
        forces = {(tip, 1): -1000.0, (tip, 0): 250.0}
        out, _, info = self.solve(nodes, elements, fixes, forces, self.E, self.NU, self.T)
        u = [v for row in out for v in row[2:4]]
        internal = internal_forces(nodes, elements, u, self.E, self.NU, self.T)
        for n, row in enumerate(out):
            for axis in (0, 1):
                residual = internal[2 * n + axis] - forces.get((n, axis), 0.0)
                self.close(row[4 + axis], residual, 1000.0, 1e-6)
                if (n, axis) not in fixes:
                    self.close(residual, 0.0, 1000.0, 1e-6)
        rx = sum(out[n][4] for n, a in fixes if a == 0)
        ry = sum(out[n][5] for n, a in fixes if a == 1)
        self.close(rx, -250.0, 1000.0)
        self.close(ry, 1000.0, 1000.0)
        moment = sum(nodes[n][0] * out[n][5] - nodes[n][1] * out[n][4] for (n, a) in fixes if a == 0)
        applied = sum(nodes[n][0] * f if a == 1 else -nodes[n][1] * f for (n, a), f in forces.items())
        self.close(moment + applied, 0.0, abs(applied))
        for value in info["equilibrium"]:
            self.close(value, 0.0, 2000.0)
        self.assertLess(u[2 * tip + 1], 0.0)

    def test_prescribed_rigid_motion_has_no_stress(self):
        nodes, elements = grid(3, 3, 1.0, 1.0, distort=0.2)
        move = lambda x, y: (5.0 - 1e-3 * y, -2.0 + 1e-3 * x)
        fixes = {(n, a): move(*nodes[n])[a] for n in (0, 3) for a in (0, 1)}
        out, out_elements, _ = self.solve(nodes, elements, fixes, {})
        for (x, y), row in zip(nodes, out):
            self.close(row[2], move(x, y)[0], 5.0)
            self.close(row[3], move(x, y)[1], 5.0)
        for row in out_elements:
            self.assertLess(row[3], 210e9 * 1e-3 * 1e-6)

    def test_scales_and_orientation(self):
        """Extreme but representable scales, and clockwise elements."""
        for length, young, force in ((1e-160, 210e9, 1e-10), (1e150, 1e200, 1e150),
                                     (1.0, 1e-200, 1e-205), (1.0, 210e9, 1e-200),
                                     (1.0, 210e9, 1e200)):
            nodes = [(0.0, 0.0), (length, 0.0), (length, length), (0.0, length)]
            elements = [(0, 2, 1), (0, 3, 2)]
            fixes = {(0, 0): 0.0, (0, 1): 0.0, (3, 0): 0.0}
            forces = {(1, 0): force / 2, (2, 0): force / 2}
            out, out_elements, _ = self.solve(nodes, elements, fixes, forces, young, 0.3, 1.0)
            strain = force / length / young
            self.close(out[1][2] / length, strain, strain)
            self.close(out_elements[0][0] * length / force, 1.0, 1.0)

    def test_zero_load_and_determinism(self):
        nodes, elements, fixes, forces = self.uniaxial(1e6)
        first = run(model_text(nodes, elements, fixes, forces))
        self.assertEqual(first.stdout, run(model_text(nodes, elements, fixes, forces)).stdout)
        out, _, info = self.solve(nodes, elements, fixes, {})
        self.assertEqual(info["iterations"], 0)
        self.assertTrue(all(row[2:] == [0.0] * 4 for row in out))

    def test_thousands_of_dofs(self):
        nodes, elements, fixes, forces = self.uniaxial(1e6, nx=80, ny=40)
        out, _, info = self.solve(nodes, elements, fixes, forces, self.E, self.NU, self.T)
        for (x, _), row in zip(nodes, out):
            self.close(row[2], 1e6 / self.E * x, 1e6 / self.E * self.W, 1e-6)
        self.assertLessEqual(info["residual"], 1e-8)


class Scales(Base):
    """One right isoceles triangle, nu = 0: node 1 held, node 2 on a roller, a
    force f along x at node 2. Then ux2 = 2 f / (E t), R1x = -f and
    sxx = 2 f / (t side)."""

    TRIANGLE = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    HELD = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
    SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    TWO = [(0, 1, 2), (0, 2, 3)]
    ROLLER = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}

    def exact(self, got, want):
        self.close(got, want, abs(want), 1e-12)

    def refuse(self, message, *args, **kwargs):
        result = run(model_text(*args, **kwargs))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(message, result.stderr)

    def test_load_and_reaction_scales(self):
        for f, e, t in ((7e-24, 1e300, 1e-300),  # f / E is subnormal
                        (7e-24, 1e-300, 1e280),  # the inverse
                        (1e300, 1e200, 1e200),   # E t overflows
                        (1e-300, 1e-200, 1e-100)):  # E t is near underflow
            with self.subTest(f=f, e=e, t=t):
                out, elements, _ = self.solve(self.TRIANGLE, [(0, 1, 2)], self.HELD,
                                              {(1, 0): f}, e, 0.0, t)
                self.exact(out[1][2], 2 * (f / (e * t) if 0 < e * t < math.inf else f / e / t))
                self.exact(out[0][4], -f)
                self.exact(elements[0][0], 2 * (f / t))
                u = [v for row in out for v in row[2:4]]
                internal = internal_forces(self.TRIANGLE, [(0, 1, 2)], u, e, 0.0, t)
                self.exact(internal[2], f)
                for dof in (3, 4, 5):
                    self.close(internal[dof], 0.0, f, 1e-12)

    def test_stress_from_a_strain_below_the_f64_range(self):
        side = 1e200
        nodes = [(x * side, y * side) for x, y in self.SQUARE]
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0, (3, 0): 0.0,
                 (1, 0): 1e-200, (2, 0): 1e-200}
        out, elements, _ = self.solve(nodes, self.TWO, fixes, {}, 1e200, 0.0, 1.0)
        for sxx, _, _, vm in elements:
            self.exact(sxx, 1e-200)
            self.exact(vm, 1e-200)
        self.exact(out[1][4], 0.5)
        self.exact(out[0][4], -0.5)

    def test_results_outside_the_range_are_refused(self):
        tri, one = self.TRIANGLE, [(0, 1, 2)]
        # sxx = 1.4e-323 Pa although u and the reactions are ordinary numbers.
        self.refuse("stresses leave", tri, one, self.HELD, {(1, 0): 7e-24}, 1e-300, 0.0, 1e300)
        self.refuse("stresses leave", tri, one, self.HELD, {(1, 0): 1e300}, 1e200, 0.0, 1e-20)
        # Reactions of 5e319 N and 5e-321 N from a prescribed displacement.
        moved = dict(self.HELD, **{})
        moved[(1, 0)] = 1.0
        self.refuse("f64 range", tri, one, moved, {}, 1e300, 0.0, 1e20)
        moved[(1, 0)] = 1e-20
        self.refuse("f64 range", tri, one, moved, {}, 1.0, 0.0, 1e-300)
        # Data 400 decades apart cannot share one solve.
        moved[(1, 0)] = 1e200
        self.refuse("f64 range", tri, one, moved, {(2, 1): 1e-200}, 1.0, 0.0, 1.0)

    def test_moment_outside_the_range_is_refused(self):
        nodes = [(x * 1e200, y * 1e200) for x, y in self.SQUARE]
        self.refuse("moment leaves", nodes, self.TWO, self.ROLLER, {(2, 0): 1e150}, 1.0, 0.0, 1.0)

    def two_squares(self, small):
        nodes, elements, fixes = [], [], {}
        for origin, side in ((0.0, 1.0), (2.0, small)):
            n = len(nodes)
            nodes += [(origin + x * side, y * side) for x, y in self.SQUARE]
            elements += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
            fixes.update({(n, 0): 0.0, (n, 1): 0.0, (n + 1, 1): 0.0})
        return nodes, elements, fixes

    def test_supports_are_judged_in_each_part_own_size(self):
        nodes, elements, fixes = self.two_squares(1e-10)
        self.solve(nodes, elements, fixes, {(2, 0): 1.0, (6, 0): 1.0})
        del fixes[(5, 1)]
        result = run(model_text(nodes, elements, fixes, {(2, 0): 1.0}))
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("mechanism", result.stderr)

    def test_lightly_loaded_separate_part_is_solved(self):
        strip, triangles = grid(8, 3, 4.0, 1.0, distort=0.2)
        nodes = self.TRIANGLE + [(x + 3, y) for x, y in strip]
        elements = [(0, 1, 2)] + [tuple(i + 3 for i in t) for t in triangles]
        fixes = dict(self.HELD)
        fixes.update({(3 + j * 9, a): 0.0 for j in range(4) for a in (0, 1)})
        tip = 3 + 8
        alone, _, _ = self.solve(nodes, elements, fixes, {(tip, 1): 1.0}, 1.0, 0.3, 1.0)
        for small in (1e-12, 1e-20):
            with self.subTest(small=small):
                out, _, info = self.solve(nodes, elements, fixes,
                                          {(2, 0): 1.0, (tip, 1): small}, 1.0, 0.3, 1.0)
                for got, want in zip(out[3:], alone[3:]):
                    for a in (2, 3):
                        self.close(got[a], want[a] * small, abs(alone[tip][3]) * small)
                self.assertLessEqual(info["residual"], 1e-8)

    def test_free_and_total_dofs_are_reported(self):
        result = run(model_text(self.TRIANGLE, [(0, 1, 2)], self.HELD, {(1, 0): 1.0}))
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], "# catory plane: nodes 3 elements 1 dofs 6")
        self.assertEqual(lines[1], "# dofs total 6 free 3")


class ThermalCoupling(Base):
    E, NU, T = 210e9, 0.3, 0.01
    TRIANGLE = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    ALL_FIXED = {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.0,
                 (2, 0): 0.0, (2, 1): 0.0}

    def force_of(self, nodes, t, eps, e, nu):
        """Equivalent nodal thermal force of one element from the formula."""
        (x1, y1), (x2, y2), (x3, y3) = nodes
        det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = abs(det) / 2
        grad = [((y2 - y3), (x3 - x2)), ((y3 - y1), (x1 - x3)), ((y1 - y2), (x2 - x1))]
        grad = [(gx / det, gy / det) for gx, gy in grad]
        s = e * eps / (1 - nu) * t
        return [(s * gx * area, s * gy * area) for gx, gy in grad]

    def test_free_expansion_and_contraction(self):
        nx, ny = 4, 3
        nodes, elements = grid(nx, ny, 2.0, 1.0, distort=0.2)
        left_bottom, left_top = 0, nx
        fixes = {(left_bottom, 0): 0.0, (left_bottom, 1): 0.0, (left_top, 1): 0.0}
        ref = 300.0
        for alpha, delta in ((2.3e-5, 10.0), (2.3e-5, -10.0), (-1.2e-5, 33.0)):
            eps = alpha * delta
            temperatures = [ref + delta] * len(nodes)
            out, out_elements, info = self.solve(
                nodes, elements, fixes, {}, self.E, self.NU, self.T,
                expansion=(alpha, ref), temperatures=temperatures)
            for (x, y), row in zip(nodes, out):
                self.close(row[2], eps * x, abs(eps) * 2.0)
                self.close(row[3], eps * y, abs(eps) * 1.0)
            scale = self.E * abs(eps)
            for sxx, syy, sxy, vm in out_elements:
                self.close(sxx, 0.0, scale)
                self.close(syy, 0.0, scale)
                self.close(sxy, 0.0, scale)
                self.close(vm, 0.0, scale)
            for value in info["equilibrium"]:
                self.close(value, 0.0, self.E * self.T * abs(eps))
            self.assertLessEqual(info["residual"], 1e-8)

    def test_uniform_temperature_fully_clamped(self):
        e, nu, t, alpha, ref, delta = 1000.0, 0.25, 0.1, 1e-4, 20.0, 10.0
        nodes, elements = [(0.0, 0.0), (2.0, 0.0), (0.0, 1.0)], [(0, 1, 2)]
        fixes = {(n, a): 0.0 for n in range(3) for a in (0, 1)}
        out, out_elements, info = self.solve(
            nodes, elements, fixes, {}, e, nu, t, expansion=(alpha, ref),
            temperatures=[ref + delta] * 3)
        eps = alpha * delta
        sigma = -e * eps / (1 - nu)
        for row in out:
            self.exact(row[2], 0.0)
            self.exact(row[3], 0.0)
        sxx, syy, sxy, vm = out_elements[0]
        self.close(sxx, sigma, abs(sigma))
        self.close(syy, sigma, abs(sigma))
        self.exact(sxy, 0.0)
        self.close(vm, abs(sigma), abs(sigma))
        expected = self.force_of(nodes, t, eps, e, nu)
        for (row, (fx, fy)) in zip(out, expected):
            self.close(row[4], -fx, max(abs(fx), abs(fy), abs(sigma) * t))
            self.close(row[5], -fy, max(abs(fx), abs(fy), abs(sigma) * t))
        for value in info["equilibrium"]:
            self.close(value, 0.0, abs(sigma) * t)
        self.assertEqual(info["iterations"], 0)

    def exact(self, got, want):
        self.close(got, want, abs(want), 1e-12)

    def test_element_average_temperature(self):
        # Two triangles with different nodal averages: every element sees its own.
        e, nu, t, alpha, ref = 1000.0, 0.2, 0.5, 2e-4, 10.0
        nodes = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        elements = [(0, 1, 2), (0, 2, 3)]
        temperatures = [11.0, 13.0, 17.0, 19.0]
        fixes = {(n, a): 0.0 for n in range(4) for a in (0, 1)}
        out, out_elements, _ = self.solve(
            nodes, elements, fixes, {}, e, nu, t, expansion=(alpha, ref),
            temperatures=temperatures)
        for tri, row in zip(elements, out_elements):
            mean = sum(temperatures[n] for n in tri) / 3.0
            eps = alpha * (mean - ref)
            sigma = -e * eps / (1 - nu)
            self.close(row[0], sigma, abs(sigma))
            self.close(row[1], sigma, abs(sigma))
            self.close(row[2], 0.0, abs(sigma))
            self.close(row[3], abs(sigma), abs(sigma))
        # Sum of all reactions is zero and the thermal load itself balances.
        sx = sum(row[4] for row in out)
        sy = sum(row[5] for row in out)
        mx = sum(nodes[n][0] * out[n][5] - nodes[n][1] * out[n][4] for n in range(4))
        scale = e * t * alpha * 10.0
        self.close(sx, 0.0, scale)
        self.close(sy, 0.0, scale)
        self.close(mx, 0.0, scale)

    def test_thermal_plus_mechanical_reactions_and_direct(self):
        e, nu, t = 210e9, 0.3, 0.01
        nx, ny = 4, 2
        nodes, elements = grid(nx, ny, 2.0, 1.0, distort=0.1)
        left = [j * (nx + 1) for j in range(ny + 1)]
        fixes = {(n, a): 0.0 for n in left for a in (0, 1)}
        forces = {(ny * (nx + 1) + 2, 1): -1000.0, (ny * (nx + 1) + nx, 1): -500.0}
        temperatures = [300.0 + 20.0 * x for x, _ in nodes]
        kwargs = dict(expansion=(1.2e-5, 300.0), temperatures=temperatures)
        cg = run(model_text(nodes, elements, fixes, forces, e, nu, t, **kwargs))
        direct = run(model_text(nodes, elements, fixes, forces, e, nu, t, **kwargs), ("--direct",))
        self.assertEqual(cg.returncode, 0, cg.stderr)
        self.assertEqual(direct.returncode, 0, direct.stderr)
        cg_out, cg_el, cg_info = parse(cg.stdout)
        d_out, d_el, d_info = parse(direct.stdout)
        for a, b in zip(cg_out, d_out):
            for x, y in zip(a[2:], b[2:]):
                self.close(x, y, 1000.0, 1e-8)
        for a, b in zip(cg_el, d_el):
            for x, y in zip(a, b):
                self.close(x, y, e * 1e-4, 1e-8)
        for value in cg_info["equilibrium"]:
            self.close(value, 0.0, 1500.0)
        # Reactions oppose the applied forces plus the self-equilibrated thermal load.
        fx = sum(cg_out[n][4] for n, a in fixes if a == 0)
        fy = sum(cg_out[n][5] for n, a in fixes if a == 1)
        self.close(fx, 0.0, 1500.0)
        self.close(fy, 1500.0, 1500.0)

    def test_thermal_extreme_scales(self):
        # E t alpha dT = 1e200: E t overflows f64, but stress and reactions fit.
        e, nu, t = 1e200, 0.25, 1e200
        alpha, delta = 1e-200, 1.0
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
        out, out_elements, _ = self.solve(
            self.TRIANGLE, [(0, 1, 2)], fixes, {}, e, nu, t,
            expansion=(alpha, 0.0), temperatures=[delta] * 3)
        eps = alpha * delta
        for (x, y), row in zip(self.TRIANGLE, out):
            self.close(row[2], eps * x, eps)
            self.close(row[3], eps * y, eps)
        for row in out_elements:
            self.close(row[0], 0.0, e * eps)
        # A thermal strain below the f64 range still gives its stress.
        e, nu, t = 1e200, 0.0, 1.0
        alpha, delta = 1e-200, 1e-200
        fixes = {(n, a): 0.0 for n in range(3) for a in (0, 1)}
        out, out_elements, _ = self.solve(
            self.TRIANGLE, [(0, 1, 2)], fixes, {}, e, nu, t,
            expansion=(alpha, 0.0), temperatures=[delta] * 3)
        want = -e * alpha * delta
        self.close(out_elements[0][0], want, abs(want), 1e-12)
        self.close(out_elements[0][1], want, abs(want), 1e-12)

    def test_extreme_scaled_thermal_load_keeps_reactions(self):
        # Uniform heating and the applied forces cancel exactly. Near
        # E t = 2^518 the solver's scaled stiffness makes the old reaction
        # conversion leave the f64 range, although physical reactions fit.
        for k in (517, 600):
            a = 2.0 ** -k
            fixes = {(i, j): 0.001 if (i, j) == (1, 0) else 0.0
                     for i in range(3) for j in range(2) if (i, j) != (2, 1)}
            forces = {(0, 0): a, (0, 1): a, (1, 0): -a, (2, 1): -a}
            plain = run(model_text(self.TRIANGLE, [(0, 1, 2)], fixes, {},
                                   2.0 ** (k + 1), 0.0, 1.0))
            self.assertEqual(plain.returncode, 0, plain.stderr)
            want, _, _ = parse(plain.stdout)
            for options in ((), ("--direct",)):
                with self.subTest(k=k, options=options):
                    result = run(model_text(
                        self.TRIANGLE, [(0, 1, 2)], fixes, forces,
                        2.0 ** (k + 1), 0.0, 1.0,
                        expansion=(a, 0.0), temperatures=[a] * 3), options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
                    out, _, info = parse(result.stdout)
                    for want_row, got_row in zip(want, out):
                        for reference, value in zip(want_row[2:], got_row[2:]):
                            self.close(value, reference,
                                       max(abs(reference), 1e-300), 1e-12)
                    self.assertLessEqual(info["residual"], 1e-8)

    def test_thermal_input_rejections(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        base = model_text(nodes, [(0, 1, 2)], self.ALL_FIXED, {}, 1.0, 0.0, 1.0,
                          expansion=(1e-5, 0.0), temperatures=[1.0, 1.0, 1.0])
        good = run(base)
        self.assertEqual(good.returncode, 0, good.stderr)
        cases = (
            (base.replace("expansion 1e-05 0.0\n", "expansion 1e-05 0.0\nexpansion 1e-05 0.0\n"),
             "expansion is given twice"),
            (base.replace("expansion 1e-05 0.0\n", "expansion 1e-05\n"), "expected: expansion"),
            (base.replace("expansion 1e-05 0.0\n", ""), "'temperature' requires"),
            (base.replace("temperature 3 1.0\n", ""), "missing temperature for node 3"),
            (base.replace("temperature 3 1.0\n", "temperature 3 1.0\ntemperature 3 1.0\n"),
             "already given"),
            (base.replace("temperature 3 1.0\n", "temperature 4 1.0\n"), "node does not exist"),
            (base.replace("expansion 1e-05 0.0", "expansion nan 0.0"), "not finite"),
            (base.replace("expansion 1e-05 0.0", "expansion 1e-05 inf"), "not finite"),
        )
        for text, message in cases:
            with self.subTest(message=message):
                result = run(text)
                self.assertEqual((result.returncode, result.stdout), (2, ""), result.stderr)
                self.assertIn(message, result.stderr)


class MultiMaterial(Base):
    SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    TWO = [(0, 1, 2), (0, 2, 3)]
    ALL_FIXED = {(n, a): 0.0 for n in range(4) for a in (0, 1)}
    CASE_NODES = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    CASE_TWO = [(0, 1, 2), (1, 3, 2)]
    CASE_ZERO_FIXES = {
        (0, 0): 1.0, (0, 1): 0.0, (1, 0): 1.0, (1, 1): 0.0,
        (2, 0): 1.0, (2, 1): 0.0, (3, 0): 0.0, (3, 1): 0.0,
    }
    CASE_THERMAL_FIXES = {
        (0, 0): 0.0, (0, 1): 0.0, (1, 0): 1.0, (1, 1): 0.0,
        (2, 0): 0.0, (2, 1): 1.0, (3, 0): 1.0, (3, 1): 1.0,
    }

    @staticmethod
    def thermal_force(nodes, tri, t, eps, e, nu):
        """Independent equivalent thermal nodal force of one triangle."""
        (x1, y1), (x2, y2), (x3, y3) = (nodes[n] for n in tri)
        det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = abs(det) / 2
        grad = [((y2 - y3) / det, (x3 - x2) / det),
                ((y3 - y1) / det, (x1 - x3) / det),
                ((y1 - y2) / det, (x2 - x1) / det)]
        s = e * eps / (1 - nu) * t
        return [(s * gx * area, s * gy * area) for gx, gy in grad]

    @staticmethod
    def stress_forces(nodes, elements, stresses, t):
        """Internal nodal forces (N) from the printed element stresses alone."""
        forces = [[0.0, 0.0] for _ in nodes]
        for tri, stress in zip(elements, stresses):
            (x1, y1), (x2, y2), (x3, y3) = (nodes[i] for i in tri)
            det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
            area = abs(det) / 2.0
            grad = [((y2 - y3) / det, (x3 - x2) / det),
                    ((y3 - y1) / det, (x1 - x3) / det),
                    ((y1 - y2) / det, (x2 - x1) / det)]
            sxx, syy, sxy = stress[:3]
            for (gx, gy), node in zip(grad, tri):
                forces[node][0] += t * area * (gx * sxx + gy * sxy)
                forces[node][1] += t * area * (gy * syy + gx * sxy)
        return forces

    def extreme_case(self, thermal, high_contrast, fixes=None):
        if thermal:
            return model_text(
                self.CASE_NODES, self.CASE_TWO,
                self.CASE_THERMAL_FIXES if fixes is None else fixes, {},
                1.0, 0.0, 1.0, expansion=(0.0, 0.0),
                temperatures=[1.0] * 4,
                materials={0: (1e20, 0.0)} if high_contrast else None,
                alphas={0: 1.0})
        return model_text(
            self.CASE_NODES, self.CASE_TWO,
            self.CASE_ZERO_FIXES if fixes is None else fixes, {},
            1.0, 0.0, 1.0,
            materials={0: (1e20, 0.0)} if high_contrast else None)

    def test_extreme_contrast_all_prescribed_matches_homogeneous(self):
        mechanical = [[0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, -0.5, math.sqrt(1.75)]]
        thermal = [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0]]
        for thermal_case, expected in ((False, mechanical), (True, thermal)):
            for options in ((), ("--direct",)):
                with self.subTest(thermal=thermal_case, options=options):
                    result = run(self.extreme_case(thermal_case, True), options)
                    homogeneous = run(self.extreme_case(thermal_case, False), options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(homogeneous.returncode, 0, homogeneous.stderr)
                    self.assertEqual(result.stderr, "")
                    # The all-prescribed solution and its stresses are unchanged
                    # by E1 = 1e20: the soft element carries all reactions.
                    self.assertEqual(result.stdout, homogeneous.stdout)
                    out, elements, info = parse(result.stdout)
                    for got, want in zip(elements, expected):
                        for a, b in zip(got, want):
                            self.close(a, b, max(abs(b), 1.0), 1e-12)
                    forces = self.stress_forces(
                        self.CASE_NODES, self.CASE_TWO, expected, 1.0)
                    scale = max(abs(v) for pair in forces for v in pair)
                    for row, (fx, fy) in zip(out, forces):
                        self.close(row[4], fx, scale, 1e-12)
                        self.close(row[5], fy, scale, 1e-12)
                    for value in info["equilibrium"]:
                        self.close(value, 0.0, scale, 1e-12)
        # Explicit witnesses from the reproduced cases.
        out, _, _ = parse(run(self.extreme_case(False, True)).stdout)
        self.close(out[1][4], 0.25, 1.0, 1e-12)
        self.close(out[2][4], 0.5, 1.0, 1e-12)
        out, _, _ = parse(run(self.extreme_case(True, True)).stdout)
        self.close(out[1][5], -0.5, 1.0, 1e-12)
        self.close(out[2][4], -0.5, 1.0, 1e-12)

    def test_extreme_contrast_free_dof_is_refused(self):
        for thermal_case in (False, True):
            free = dict(self.CASE_THERMAL_FIXES if thermal_case else self.CASE_ZERO_FIXES)
            del free[(3, 0)]
            for options in ((), ("--direct",)):
                with self.subTest(thermal=thermal_case, options=options):
                    result = run(self.extreme_case(thermal_case, True, free), options)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("loses stiffness terms", result.stderr)
                    self.assertIn("free dofs", result.stderr)
                    # The homogeneous witness with the same free dof still solves.
                    witness = run(self.extreme_case(thermal_case, False, free), options)
                    self.assertEqual(witness.returncode, 0, witness.stderr)

    def test_contrast_two_geometry_noise_is_accepted(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (0.4, 0.1), (0.0, -1.0)]
        elements = [(0, 1, 2), (1, 0, 3)]
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.0}
        text = model_text(nodes, elements, fixes, {(2, 0): 1.0},
                          1.0, 0.25, 1.0,
                          materials={1: (2.0, 0.25)})
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                out, _, info = parse(result.stdout)
                self.close(out[2][2], 0.5, 1.0, 1e-12)
                self.close(out[2][3], 0.0, 1.0, 1e-12)
                self.close(info["residual"], 0.0, 1.0, 1e-12)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 1.0, 1e-12)
        # With node 2 x free the cancelled entry sits in the free system too.
        released = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
        free_text = model_text(nodes, elements, released, {(2, 0): 1.0},
                               1.0, 0.25, 1.0,
                               materials={1: (2.0, 0.25)})
        for options in ((), ("--direct",)):
            with self.subTest(released=options):
                result = run(free_text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                _, _, info = parse(result.stdout)
                self.assertLessEqual(info["residual"], 1e-8)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 1.0, 1e-12)

    def test_near_aligned_geometry_is_accepted_in_every_order_and_solver(self):
        orders = (
            ([(0, 1, 2), (1, 0, 3)], {1: (2.0, 0.25)}, 0),  # soft, stiff
            ([(1, 0, 3), (0, 1, 2)], {0: (2.0, 0.25)}, 1),  # stiff, soft
            ([(2, 1, 0), (1, 3, 0)], {1: (2.0, 0.25)}, 0),  # reversed corners
        )
        offsets = (0.0, 1e-14, 1e-16, 1e-17, 1e-18, -1e-17)
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.0}
        for element_list, materials, soft in orders:
            for x in offsets:
                nodes = [(0.0, 0.0), (1.0, 0.0), (x, 1.0), (0.5, -1.0)]
                text = model_text(nodes, element_list, fixes, {(2, 0): 1.0},
                                  1.0, 0.25, 1.0, materials=materials)
                for options in ((), ("--direct",)):
                    with self.subTest(order=element_list, x=x, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stderr, "")
                        out, elements, info = parse(result.stdout)
                        self.close(out[2][2], 5.0, 5.0, 1e-12)
                        self.close(out[2][3], 0.0, 1.0, 1e-12)
                        self.close(elements[soft][0], 0.0, 1.0, 1e-12)
                        self.close(elements[soft][1], 0.0, 1.0, 1e-12)
                        self.close(elements[soft][2], 2.0, 2.0, 1e-12)
                        self.close(elements[soft][3], 2.0 * math.sqrt(3.0), 3.0, 1e-12)
                        self.assertLessEqual(info["residual"], 1e-12)
                        for value in info["equilibrium"]:
                            self.close(value, 0.0, 1.0, 1e-12)

    def test_near_aligned_geometry_with_prescribed_and_free_dofs(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (1e-17, 1.0), (0.5, -1.0)]
        elements = [(0, 1, 2), (1, 0, 3)]
        materials = {1: (2.0, 0.25)}
        cases = (
            # The swallowed pair is on the prescribed base edge.
            ({(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.0}, True),
            # One of the pair is free.
            ({(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}, True),
            # Both dofs of the swallowed pair are free.
            ({(0, 0): 0.0, (0, 1): 0.0, (3, 1): 0.0}, False),
            # Every dof prescribed: the field is known, so the check is off.
            ({(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.0,
              (2, 0): 5.0, (2, 1): 0.0, (3, 0): 0.0, (3, 1): 0.0}, True),
        )
        for fixes, analytic in cases:
            text = model_text(nodes, elements, fixes, {(2, 0): 1.0},
                              1.0, 0.25, 1.0, materials=materials)
            for options in ((), ("--direct",)):
                with self.subTest(fixes=fixes, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
                    out, out_elements, info = parse(result.stdout)
                    self.assertLessEqual(info["residual"], 1e-8)
                    for value in info["equilibrium"]:
                        self.close(value, 0.0, 5.0, 1e-12)
                    if analytic:
                        self.close(out[2][2], 5.0, 5.0, 1e-12)
                        self.close(out[2][3], 0.0, 1.0, 1e-12)
                        self.close(out_elements[0][2], 2.0, 2.0, 1e-12)

    def test_near_aligned_geometry_still_refuses_extreme_contrast_loss(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (1e-17, 1.0), (0.5, -1.0)]
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.0}
        orders = (
            ([(0, 1, 2), (1, 0, 3)], {1: (1e20, 0.25)}),
            ([(1, 0, 3), (0, 1, 2)], {0: (1e20, 0.25)}),
        )
        for element_list, materials in orders:
            text = model_text(nodes, element_list, fixes, {(2, 0): 1.0},
                              1.0, 0.25, 1.0, materials=materials)
            for options in ((), ("--direct",)):
                with self.subTest(order=element_list, options=options):
                    result = run(text, options)
                    self.assertEqual((result.returncode, result.stdout), (2, ""),
                                     result.stderr)
                    self.assertIn("loses stiffness terms", result.stderr)
                    self.assertIn("free dofs", result.stderr)

    def test_two_materials_in_series_pcg_and_direct(self):
        nx, ny, width, height, t = 8, 2, 2.0, 1.0, 0.01
        nodes, elements = grid(nx, ny, width, height)
        props = [(210e9, 0.3), (70e9, 0.2)]
        materials = []
        for tri in elements:
            center = sum(nodes[n][0] for n in tri) / 3.0
            materials.append(props[0] if center < 1.0 else props[1])
        sigma = 50e6
        total = sigma * t * height
        fixes = {(n, 1): 0.0 for n in range(len(nodes))}
        for j in range(ny + 1):
            fixes[(j * (nx + 1), 0)] = 0.0
        segment = sigma * t * height / ny
        forces = {}
        for j in range(ny + 1):
            node = j * (nx + 1) + nx
            forces[(node, 0)] = segment * (0.5 if j in (0, ny) else 1.0)
        text = model_text(nodes, elements, fixes, forces, 1.0, 0.4, t,
                          materials={i: p for i, p in enumerate(materials)})
        outputs = {}
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                outputs[options] = result.stdout
                out, out_elements, info = parse(result.stdout)
                strains = [sigma * (1 - nu * nu) / e for e, nu in props]
                max_u = abs(strains[0]) * 1.0 + abs(strains[1]) * 1.0
                for (x, y), row in zip(nodes, out):
                    want = strains[0] * x if x <= 1.0 else strains[0] + strains[1] * (x - 1.0)
                    self.close(row[2], want, max_u)
                    self.close(row[3], 0.0, max_u)
                for row, (e, nu) in zip(out_elements, materials):
                    sy = nu * sigma
                    vm = abs(sigma) * math.sqrt(1 - nu + nu * nu)
                    self.close(row[0], sigma, abs(sigma))
                    self.close(row[1], sy, abs(sigma))
                    self.close(row[2], 0.0, abs(sigma))
                    self.close(row[3], vm, abs(sigma))
                u = [v for row in out for v in row[2:4]]
                internal = internal_forces(nodes, elements, u, 0.0, 0.0, t,
                                           materials=materials)
                for n, row in enumerate(out):
                    for axis in (0, 1):
                        load = forces.get((n, axis), 0.0)
                        self.close(row[4 + axis], internal[2 * n + axis] - load,
                                   total, 1e-6)
                for value, scale in zip(info["equilibrium"], (total, total, total * width)):
                    self.close(value, 0.0, scale, 1e-6)
                self.assertLessEqual(info["residual"], 1e-8)
        cg_nodes, cg_elements, _ = parse(outputs[()])
        d_nodes, d_elements, _ = parse(outputs[("--direct",)])
        for a, b in zip(cg_nodes, d_nodes):
            for index, (x, y) in enumerate(zip(a[2:], b[2:])):
                scale = max(abs(x), abs(y)) if index < 2 else total
                self.close(x, y, scale, 1e-8)
        for a, b in zip(cg_elements, d_elements):
            for x, y in zip(a, b):
                self.close(x, y, max(abs(x), abs(y), abs(sigma) * 1e-6), 1e-8)

    def test_blocked_thermal_expansion_uses_local_materials(self):
        props = [(210e9, 0.3), (70e9, 0.2)]
        alphas = [1.2e-5, 2.4e-5]
        ref, t = 10.0, 0.01
        temperatures = [11.0, 14.0, 17.0, 20.0]
        text = model_text(self.SQUARE, self.TWO, self.ALL_FIXED, {},
                          1.0, 0.4, t, expansion=(1e-5, ref),
                          temperatures=temperatures,
                          materials={i: p for i, p in enumerate(props)},
                          alphas={i: a for i, a in enumerate(alphas)})
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                out, out_elements, info = parse(result.stdout)
                expected = [[0.0, 0.0] for _ in self.SQUARE]
                for e, tri in enumerate(self.TWO):
                    mean = sum(temperatures[n] for n in tri) / 3.0
                    eps = alphas[e] * (mean - ref)
                    young, nu = props[e]
                    sigma = -young * eps / (1 - nu)
                    self.close(out_elements[e][0], sigma, abs(sigma))
                    self.close(out_elements[e][1], sigma, abs(sigma))
                    self.close(out_elements[e][2], 0.0, abs(sigma))
                    self.close(out_elements[e][3], abs(sigma), abs(sigma))
                    for n, (fx, fy) in zip(tri, self.thermal_force(
                            self.SQUARE, tri, t, eps, young, nu)):
                        expected[n][0] -= fx
                        expected[n][1] -= fy
                scale = sum(abs(v) for pair in expected for v in pair)
                for row, (rx, ry) in zip(out, expected):
                    self.close(row[2], 0.0, 1.0)
                    self.close(row[3], 0.0, 1.0)
                    self.close(row[4], rx, scale)
                    self.close(row[5], ry, scale)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, scale)
                self.assertEqual(info["iterations"], 0)

    def test_overrides_keep_homogeneous_result_and_accept_any_order(self):
        temperatures = [11.0, 14.0, 17.0, 20.0]
        base = model_text(self.SQUARE, self.TWO, self.ALL_FIXED, {},
                          2e9, 0.3, 0.01, expansion=(1.2e-5, 10.0),
                          temperatures=temperatures)
        expected = run(base)
        self.assertEqual(expected.returncode, 0, expected.stderr)
        appended = model_text(
            self.SQUARE, self.TWO, self.ALL_FIXED, {}, 2e9, 0.3, 0.01,
            expansion=(1.2e-5, 10.0), temperatures=temperatures,
            materials={0: (2e9, 0.3), 1: (2e9, 0.3)},
            alphas={0: 1.2e-5, 1: 1.2e-5})
        overrides = (
            f"material_element 2 {2e9!r} {0.3!r}\n"
            f"material_element 1 {2e9!r} {0.3!r}\n"
            f"expansion_element 2 {1.2e-5!r}\n"
            f"expansion_element 1 {1.2e-5!r}\n")
        cases = [base, appended, overrides + base]
        for global_e, global_alpha in ((1e300, 1e300), (1e-300, 1e-300)):
            cases.append(model_text(
                self.SQUARE, self.TWO, self.ALL_FIXED, {}, global_e, 0.45, 0.01,
                expansion=(global_alpha, 10.0), temperatures=temperatures,
                materials={0: (2e9, 0.3), 1: (2e9, 0.3)},
                alphas={0: 1.2e-5, 1: 1.2e-5}))
        for index, text in enumerate(cases):
            with self.subTest(case=index):
                result = run(text)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, expected.stdout)

    def test_local_material_extreme_scales(self):
        nx, ny, width, height, t = 4, 2, 2.0, 1.0, 1e200
        nodes, elements = grid(nx, ny, width, height)
        props = [(2e200, 0.25), (1e200, 0.2)]
        alphas = [1e-200, 2e-200]
        e_index, alpha_map = {}, {}
        for index, tri in enumerate(elements):
            center = sum(nodes[n][0] for n in tri) / 3.0
            layer = 0 if center < 1.0 else 1
            e_index[index] = props[layer]
            alpha_map[index] = alphas[layer]
        fixes = {(n, 1): 0.0 for n in range(len(nodes))}
        for j in range(ny + 1):
            fixes[(j * (nx + 1), 0)] = 0.0
        temperatures = [1.0] * len(nodes)
        text = model_text(nodes, elements, fixes, {}, 1.0, 0.4, t,
                          expansion=(1.0, 0.0), temperatures=temperatures,
                          materials=e_index, alphas=alpha_map)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                out, out_elements, info = parse(result.stdout)
                strains = [(1 + nu) * alpha for (_, nu), alpha in zip(props, alphas)]
                for (x, y), row in zip(nodes, out):
                    want = strains[0] * x if x <= 1.0 else strains[0] + strains[1] * (x - 1.0)
                    self.close(row[2], want, abs(want))
                    self.close(row[3], 0.0, abs(want))
                for row in out_elements:
                    self.close(row[0], 0.0, 2.0)
                    self.close(row[1], -2.0, 2.0)
                    self.close(row[2], 0.0, 2.0)
                    self.close(row[3], 2.0, 2.0)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 1e201, 1e-6)
                self.assertLessEqual(info["residual"], 1e-8)

    def test_unrepresentable_material_contrast_is_refused(self):
        text = model_text(
            self.SQUARE, self.TWO, self.ALL_FIXED, {}, 1.0, 0.3, 0.01,
            materials={0: (1e300, 0.3), 1: (1e-100, 0.3)})
        result = run(text)
        self.assertEqual((result.returncode, result.stdout), (2, ""), result.stderr)
        self.assertIn("material contrast of element 2", result.stderr)


class Rejections(Base):
    SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    TWO = [(0, 1, 2), (0, 2, 3)]
    CLAMP = {(0, 0): 0.0, (0, 1): 0.0, (3, 0): 0.0}

    def refuse(self, text, message, code=2):
        result = run(text)
        self.assertEqual(result.returncode, code, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(message, result.stderr)

    def square(self, nodes=None, elements=None, fixes=None, forces=None, **kwargs):
        return model_text(nodes or self.SQUARE, elements or self.TWO,
                          self.CLAMP if fixes is None else fixes,
                          forces or {(1, 0): 1.0}, **kwargs)

    def test_baseline_is_accepted(self):
        self.assertEqual(run(self.square()).returncode, 0)

    def test_degenerate_meshes(self):
        flat = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)]
        self.refuse(self.square(nodes=flat), "element 1 is degenerate")
        sliver = [(0.0, 0.0), (1.0, 0.0), (2.0, 1e-12), (0.0, 1.0)]
        self.refuse(self.square(nodes=sliver), "element 1 is degenerate")
        self.refuse(self.square(elements=[(0, 1, 1), (0, 2, 3)]), "element 1 is degenerate")
        same = [(0.0, 0.0)] * 3 + [(0.0, 1.0)]
        self.refuse(self.square(nodes=same), "element 1 is degenerate")
        self.refuse(self.square(elements=[(0, 1, 2), (0, 2, 4)]), "node 5 does not exist")

    def test_mechanisms(self):
        for fixes in ({}, {(0, 0): 0.0}, {(0, 0): 0.0, (0, 1): 0.0},
                      {(0, 0): 0.0, (1, 0): 0.0, (2, 0): 0.0},
                      {(0, 1): 0.0, (1, 1): 0.0},
                      # Two dofs hold the rotation point: still free to turn.
                      {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0}):
            with self.subTest(fixes=fixes):
                self.refuse(self.square(fixes=fixes), "mechanism")
        # A self-balanced load must not hide a free rigid motion.
        self.refuse(self.square(fixes={}, forces={(0, 0): -1.0, (1, 0): 1.0}), "mechanism")

    def test_hinge_mechanism_and_locked_hinges(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (2.0, 1.0), (1.0, 2.0)]
        hinge = [(0, 1, 2), (1, 3, 4)]
        clamp = {(0, 0): 0.0, (0, 1): 0.0, (2, 0): 0.0, (2, 1): 0.0}
        forces = {(3, 1): -1.0}
        self.refuse(model_text(nodes, hinge, clamp, forces), "mechanism")
        held = dict(clamp, **{})
        held[(3, 1)] = 0.0
        self.assertEqual(run(model_text(nodes, hinge, held, {(4, 0): 1.0})).returncode, 0)
        # Three triangles hinged in a closed loop form a stable truss.
        ring = [(0.0, 0.0), (2.0, 0.0), (1.0, 2.0), (1.0, -0.5), (2.0, 1.2), (0.0, 1.2)]
        loop = [(0, 3, 1), (1, 4, 2), (2, 5, 0)]
        support = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
        self.assertEqual(run(model_text(ring, loop, support, {(2, 1): -1.0})).returncode, 0)

    def test_orphan_node(self):
        self.refuse(self.square(nodes=self.SQUARE + [(3.0, 3.0)]), "node 5 belongs to no element")

    def test_invalid_material(self):
        for e, nu in ((0.0, 0.3), (-1.0, 0.3), (1.0, 0.5), (1.0, -1.0), (1.0, 0.7)):
            with self.subTest(e=e, nu=nu):
                self.refuse(self.square(e=e, nu=nu), "invalid material")
        self.refuse(self.square(t=0.0), "thickness")
        self.refuse(self.square(t=-1.0), "thickness")

    def test_invalid_input(self):
        base = self.square()
        for old, new, message in (
                ("thickness 0.01\n", "", "missing 'thickness'"),
                ("material 210000000000.0 0.3\n", "", "missing 'material'"),
                ("thickness 0.01", "thickness nan", "line 1"),
                ("thickness 0.01", "thickness 1e-320", "line 1"),
                ("thickness 0.01", "thickness 0.01\nthickness 0.01", "twice"),
                ("node 2 ", "node 3 ", "in order"),
                ("element 2 ", "element 1 ", "in order"),
                ("force 2 x 1.0", "force 2 z 1.0", "not x or y"),
                ("force 2 x 1.0", "force 9 x 1.0", "does not exist"),
                ("force 2 x 1.0", "force 0 x 1.0", "start at 1"),
                ("force 2 x 1.0", "force 2 x inf", "not finite"),
                ("force 2 x 1.0", "force 2 x", "expected"),
                ("force 2 x 1.0", "load 2 x 1.0", "unknown keyword"),
                ("fix 1 y 0.0", "fix 1 x 1.0", "already fixed")):
            with self.subTest(new=new):
                self.assertIn(old, base)
                self.refuse(base.replace(old, new, 1), message)
        self.refuse("", "missing")

    def test_unrepresentable_results_fail(self):
        self.refuse(self.square(forces={(1, 0): 1e300}, e=1e-20), "f64 range", code=1)
        self.refuse(self.square(forces={(1, 0): 1e-300}, e=1e200), "f64 range", code=1)

    def test_invalid_element_material_and_expansion(self):
        base = self.square(expansion=(1e-5, 0.0), temperatures=[1.0] * 4)
        material = "material_element 1 1000 0.2\n"
        expansion = "expansion_element 1 1e-5\n"
        cases = (
            (base + "material_element 1 1000\n",
             "expected: material_element id E_Pa nu"),
            (base + "material_element 1 1000 0.2 3\n",
             "expected: material_element id E_Pa nu"),
            (base + "material_element 1 0 0.2\n", "invalid material"),
            (base + "material_element 1 -1 0.2\n", "invalid material"),
            (base + "material_element 1 1000 0.5\n", "invalid material"),
            (base + "material_element 1 1000 -1\n", "invalid material"),
            (base + "material_element 1 nan 0.2\n", "not finite"),
            (base + "material_element 1 1000 inf\n", "not finite"),
            (base + material + "material_element 1 2000 0.2\n", "given twice"),
            (base + "material_element 3 1000 0.2\n", "element does not exist"),
            (base + "material_element 0 1000 0.2\n", "identifiers start at 1"),
            (base + "material_element x 1000 0.2\n", "positive integer"),
            (base.replace("material 210000000000.0 0.3\n", material +
                          "material_element 2 210000000000.0 0.3\n"),
             "missing 'material'"),
            (base + "expansion_element 1\n", "expected: expansion_element id alpha_per_K"),
            (base + "expansion_element 1 1e-5 2\n",
             "expected: expansion_element id alpha_per_K"),
            (base + "expansion_element 1 nan\n", "not finite"),
            (base + "expansion_element 1 inf\n", "not finite"),
            (base + expansion + "expansion_element 1 2e-5\n", "given twice"),
            (base + "expansion_element 3 1e-5\n", "element does not exist"),
            (base + "expansion_element 0 1e-5\n", "identifiers start at 1"),
            (base + "expansion_element x 1e-5\n", "positive integer"),
            (self.square() + expansion, "'expansion_element' requires an 'expansion'"),
        )
        for text, message in cases:
            with self.subTest(message=message):
                self.refuse(text, message)

    def test_command_line(self):
        for argv in ([], ["a", "b"], ["/nonexistent/model.txt"]):
            result = subprocess.run([str(BINARY), *argv], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.startswith("plane: "))


class IndependentSystems(Base):
    """Bodies that share only supported dofs are separate linear systems."""

    E, NU, T = 210e9, 0.0, 0.01
    NODES = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (-0.5, -1.0)]
    ELEMENTS = [(0, 1, 2), (0, 3, 4)]
    FIXES = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0, (3, 1): 0.0}

    def test_small_load_beside_a_large_one_on_a_shared_support(self):
        large, small = 1e6, 1e-5
        forces = {(1, 0): large, (4, 0): small}
        out, out_elements, info = self.solve(self.NODES, self.ELEMENTS, self.FIXES, forces,
                                             self.E, self.NU, self.T)
        u = [v for row in out for v in row[2:4]]
        internal = internal_forces(self.NODES, self.ELEMENTS, u, self.E, self.NU, self.T)
        for nodes, load in (((1, 2), large), ((3, 4), small)):
            for n in nodes:
                for axis in (0, 1):
                    if (n, axis) not in self.FIXES:
                        self.close(internal[2 * n + axis], forces.get((n, axis), 0.0), load)
        self.close(out_elements[1][0], -0.001, 0.001)
        # The shared support carries both bodies.
        self.close(out[0][4], -(large + small), large)
        for n, axis in self.FIXES:
            self.close(out[n][4 + axis], internal[2 * n + axis], large)
        self.assertLessEqual(info["residual"], 1e-8)

    def test_every_dof_prescribed(self):
        fixes = {(n, a): 1e-3 * x if a == 0 else 0.0
                 for n, (x, y) in enumerate(self.NODES) for a in (0, 1)}
        out, out_elements, info = self.solve(self.NODES, self.ELEMENTS, fixes, {},
                                             self.E, self.NU, self.T)
        self.assertEqual(info["iterations"], 0)
        self.assertEqual(info["residual"], 0.0)
        for row in out_elements:
            self.close(row[0], self.E * 1e-3, self.E * 1e-3)
        u = [v for row in out for v in row[2:4]]
        internal = internal_forces(self.NODES, self.ELEMENTS, u, self.E, self.NU, self.T)
        for n, row in enumerate(out):
            for axis in (0, 1):
                self.close(row[4 + axis], internal[2 * n + axis], self.E * self.T * 1e-3)


class RepeatedForces(Base):
    """Several `force` lines on one dof add up to their exact sum, rounded once.
    Unit square of two T3 pulled by 1 N on each right node, in uniaxial stress."""

    E, NU, T = 210e9, 0.3, 0.01
    NODES = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    ELEMENTS = [(0, 1, 2), (0, 2, 3)]
    FIXES = {(0, 0): 0.0, (0, 1): 0.0, (3, 0): 0.0}

    def run_lines(self, forces, *options):
        """`forces` [(node, axis, value)], written in this order after the mesh."""
        text = model_text(self.NODES, self.ELEMENTS, self.FIXES, {}, self.E, self.NU, self.T)
        text += "".join(f"force {n + 1} {'xy'[a]} {v!r}\n" for n, a, v in forces)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text(text)
            result = subprocess.run([str(BINARY), *options, str(path)],
                                    capture_output=True, text=True, timeout=120)
        return result, len(text.splitlines())

    def output(self, forces, *options):
        result, _ = self.run_lines(forces, *options)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_cancelling_terms_keep_the_load_in_every_order(self):
        single = [(1, 0, 1.0), (2, 0, 1.0)]
        for options in ((), ("--direct",)):
            expected = self.output(single, *options)
            nodes, _, info = parse(expected)
            sigma = 2.0 / self.T
            for (x, y), row in zip(self.NODES, nodes):
                self.close(row[2], sigma / self.E * x, sigma / self.E)
                self.close(row[3], -self.NU * sigma / self.E * y, sigma / self.E)
            self.close(nodes[0][4] + nodes[3][4], -2.0, 2.0)
            for value in info["equilibrium"]:
                self.close(value, 0.0, 2.0)
            for order in itertools.permutations((1e16, 1.0, -1e16)):
                with self.subTest(options=options, order=order):
                    # Interleaved, so that the terms of a dof are not adjacent.
                    forces = [(n, 0, v) for v in order for n in (1, 2)]
                    self.assertEqual(self.output(forces, *options), expected)

    def test_sum_is_rounded_once(self):
        top = sys.float_info.max
        half = 2.0 ** -53
        for terms, total in (((1.0, half, half), 1.0 + 2 * half),
                             ((top, top, -top, -top, 1.0), 1.0),
                             ((1e300, -1e-300, -1e300, 1.0, 1e-300), 1.0),
                             ((1e16, -1e16, 0.0), 0.0)):
            for order in (terms, terms[::-1]):
                with self.subTest(order=order):
                    self.assertEqual(self.output([(1, 0, v) for v in order] + [(2, 0, 1.0)]),
                                     self.output([(1, 0, total), (2, 0, 1.0)]))

    def test_only_an_overflowing_total_is_refused(self):
        top = sys.float_info.max
        for terms in ((top, top), (-top, -top), (top, top, top), (top, -1.0, top, 1.0)):
            with self.subTest(terms=terms):
                result, lines = self.run_lines([(1, 0, v) for v in terms])
                self.assertEqual((result.returncode, result.stdout), (2, ""))
                self.assertIn(f"line {lines}: summed force overflows", result.stderr)
        # Intermediate sums beyond the range are not an error.
        self.assertEqual(self.output([(1, 0, v) for v in (top, top, -top, -top, 1.0)] + [(2, 0, 1.0)]),
                         self.output([(1, 0, 1.0), (2, 0, 1.0)]))


if __name__ == "__main__":
    unittest.main()
