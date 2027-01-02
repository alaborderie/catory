"""Tests of the built binary, standard library only.

Expected values come from closed-form solutions, or from a residual recomputed
here with a stiffness written independently of the solver (strain energy form).
Tolerances: the solver accepts a relative residual of 1e-8 and targets 1e-10;
the meshes here are small and well conditioned, so 1e-7 relative holds.
"""

import itertools
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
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
               expansion=None, temperatures=None, materials=None, alphas=None,
               plastic=None, plastic_elements=None, fractions=None,
               hyperelastic=False, frictions=None, mazars=None):
    """`nodes` [(x, y)], `elements` [(i, j, k)], `fixes` and `forces`
    {(node, axis): value}; indices from 0 here, from 1 in the file.
    `expansion` is (alpha, reference), `temperatures` is one value per node.
    `materials` maps an element index to (E, nu), `alphas` to alpha.
    `plastic` is (sy, H), `plastic_elements` maps an element index to
    (sy, H), `fractions` is a sequence of load/displacement fractions.
    `mazars` is (K0, AT, BT, AC, BC)."""
    lines = [f"thickness {t!r}", f"material {e!r} {nu!r}"]
    if hyperelastic:
        lines.append("hyperelastic")
    if expansion is not None:
        lines.append(f"expansion {expansion[0]!r} {expansion[1]!r}")
    if mazars is not None:
        lines.append("mazars " + " ".join(repr(v) for v in mazars))
    if plastic is not None:
        lines.append(f"plastic {plastic[0]!r} {plastic[1]!r}")
    lines += [f"node {i + 1} {x!r} {y!r}" for i, (x, y) in enumerate(nodes)]
    lines += [f"element {i + 1} {a + 1} {b + 1} {c + 1}" for i, (a, b, c) in enumerate(elements)]
    lines += [f"material_element {i + 1} {value[0]!r} {value[1]!r}"
              for i, value in (materials or {}).items()]
    lines += [f"expansion_element {i + 1} {value!r}"
              for i, value in (alphas or {}).items()]
    lines += [f"plastic_element {i + 1} {value[0]!r} {value[1]!r}"
              for i, value in (plastic_elements or {}).items()]
    lines += [f"friction {n + 1} {gap!r} {mu!r}"
              for n, (gap, mu) in (frictions or {}).items()]
    if temperatures is not None:
        lines += [f"temperature {i + 1} {value!r}" for i, value in enumerate(temperatures)]
    lines += [f"fix {n + 1} {'xy'[a]} {v!r}" for (n, a), v in fixes.items()]
    lines += [f"force {n + 1} {'xy'[a]} {v!r}" for (n, a), v in forces.items()]
    if fractions is not None:
        lines.append("fractions " + " ".join(repr(v) for v in fractions))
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



def parse_fraction_diagnostics(stderr):
    """Per-fraction stderr lines from the nonlinear or linear-fraction path."""
    records = {}
    iteration_re = re.compile(
        r"^# fraction (?P<f>\S+): iteration (?P<k>\d+) residual_norm (?P<r>\S+)$")
    summary_re = re.compile(
        r"^# fraction (?P<f>\S+): newton iterations (?P<n>\d+) "
        r"accepted_residual_norm (?P<r>\S+) "
        r"sum_rx_N (?P<rx>\S+) sum_fy_N (?P<fy>\S+)$")
    for line in stderr.splitlines():
        match = iteration_re.match(line)
        if match:
            item = records.setdefault(float(match.group("f")), {
                "iterations": [], "newton": None, "accepted": None,
                "sum_rx_N": None, "sum_fy_N": None})
            item["iterations"].append(
                (int(match.group("k")), float(match.group("r"))))
            continue
        match = summary_re.match(line)
        if match:
            item = records.setdefault(float(match.group("f")), {
                "iterations": [], "newton": None, "accepted": None,
                "sum_rx_N": None, "sum_fy_N": None})
            item["newton"] = int(match.group("n"))
            item["accepted"] = float(match.group("r"))
            item["sum_rx_N"] = float(match.group("rx"))
            item["sum_fy_N"] = float(match.group("fy"))
    return records


def parse_mazars_diagnostics(stderr):
    """Per-step Mazars diagnostics keyed by 1-based step index, with the
    irreversible scalar history and damage fields of every element."""
    records = {}
    iteration_re = re.compile(
        r"^# fraction (?P<f>\S+): mazars step (?P<s>\d+) iteration (?P<k>\d+) "
        r"residual_norm (?P<r>\S+)$")
    summary_re = re.compile(
        r"^# fraction (?P<f>\S+): mazars step (?P<s>\d+) iterations (?P<n>\d+) "
        r"accepted_residual_norm (?P<r>\S+) "
        r"sum_rx_N (?P<rx>\S+) sum_fy_N (?P<fy>\S+)$")
    element_re = re.compile(
        r"^# fraction (?P<f>\S+): mazars step (?P<s>\d+) element (?P<e>\d+) "
        r"kappa (?P<kappa>\S+) damage (?P<damage>\S+) eps_eq (?P<eq>\S+) "
        r"alpha_t (?P<at>\S+) alpha_c (?P<ac>\S+) "
        r"d_t (?P<dt>\S+) d_c (?P<dc>\S+)$")
    for line in stderr.splitlines():
        match = iteration_re.match(line)
        if match:
            step = int(match.group("s"))
            item = records.setdefault(step, {
                "fraction": float(match.group("f")),
                "elements": {}, "iterations": []})
            item["iterations"].append(
                (int(match.group("k")), float(match.group("r"))))
            continue
        match = summary_re.match(line)
        if match:
            step = int(match.group("s"))
            item = records.setdefault(step, {
                "fraction": float(match.group("f")),
                "elements": {}, "iterations": []})
            item.update({
                "iterations_count": int(match.group("n")),
                "accepted": float(match.group("r")),
                "sum_rx_N": float(match.group("rx")),
                "sum_fy_N": float(match.group("fy")),
            })
            continue
        match = element_re.match(line)
        if match:
            step = int(match.group("s"))
            item = records.setdefault(step, {
                "fraction": float(match.group("f")),
                "elements": {}, "iterations": []})
            item["elements"][int(match.group("e"))] = {
                "kappa": float(match.group("kappa")),
                "damage": float(match.group("damage")),
                "eps_eq": float(match.group("eq")),
                "alpha_t": float(match.group("at")),
                "alpha_c": float(match.group("ac")),
                "d_t": float(match.group("dt")),
                "d_c": float(match.group("dc")),
            }
    return records


def parse_hyperelastic_states(stderr):
    """Final state diagnostics emitted per fraction by the hyperelastic path."""
    pattern = re.compile(
        r"^# fraction (?P<f>\S+): hyperelastic energy_J (?P<e>\S+) "
        r"min_J (?P<minj>\S+) max_J (?P<maxj>\S+) "
        r"min_thickness (?P<mint>\S+) max_thickness (?P<maxt>\S+)$")
    records = {}
    for line in stderr.splitlines():
        match = pattern.match(line)
        if match:
            records[float(match.group("f"))] = {
                "energy_J": float(match.group("e")),
                "min_J": float(match.group("minj")),
                "max_J": float(match.group("maxj")),
                "min_thickness": float(match.group("mint")),
                "max_thickness": float(match.group("maxt")),
            }
    return records


def parse_friction_diagnostics(stderr):
    """Per-step contact diagnostics keyed by 1-based step index."""
    records = {}
    summary_pattern = re.compile(
        r"^# fraction (?P<f>\S+): contact step (?P<step>\d+) "
        r"active_set_iterations (?P<iters>\d+) "
        r"accepted_residual_norm (?P<res>\S+) "
        r"sum_rx_N (?P<rx>\S+) sum_fy_N (?P<fy>\S+)$")
    friction_pattern = re.compile(
        r"^# fraction (?P<f>\S+): friction step (?P<step>\d+) "
        r"active (?P<active>\d+) open (?P<open>\d+) stick (?P<stick>\d+) "
        r"slip (?P<slipcount>\d+) dissipation_J (?P<diss>\S+) "
        r"cumulative_dissipation_J (?P<cum>\S+) "
        r"max_penetration_M (?P<pen>\S+) max_slip_M (?P<maxslip>\S+)$")
    node_pattern = re.compile(
        r"^# fraction (?P<f>\S+): friction step (?P<step>\d+) "
        r"node (?P<node>\d+) status (?P<status>\S+) "
        r"normal_N (?P<n>\S+) tangential_N (?P<t>\S+) "
        r"clearance_M (?P<clearance>\S+) slip_M (?P<slip>\S+) "
        r"dissipation_J (?P<diss>\S+) clearance_tol_M (\S+)$")
    for line in stderr.splitlines():
        match = summary_pattern.match(line)
        if match:
            step = int(match.group("step"))
            item = records.setdefault(step, {
                "fraction": float(match.group("f")), "nodes": {}})
            item.update({
                "iterations": int(match.group("iters")),
                "residual": float(match.group("res")),
                "sum_rx_N": float(match.group("rx")),
                "sum_fy_N": float(match.group("fy")),
            })
            continue
        match = friction_pattern.match(line)
        if match:
            step = int(match.group("step"))
            item = records.setdefault(step, {
                "fraction": float(match.group("f")), "nodes": {}})
            item.update({
                "active": int(match.group("active")),
                "open": int(match.group("open")),
                "stick": int(match.group("stick")),
                "slip_count": int(match.group("slipcount")),
                "dissipation_J": float(match.group("diss")),
                "cumulative_dissipation_J": float(match.group("cum")),
                "max_penetration_M": float(match.group("pen")),
                "max_slip_M": float(match.group("maxslip")),
            })
            continue
        match = node_pattern.match(line)
        if match:
            step = int(match.group("step"))
            item = records.setdefault(step, {
                "fraction": float(match.group("f")), "nodes": {}})
            item["nodes"][int(match.group("node"))] = {
                "status": match.group("status"),
                "normal_N": float(match.group("n")),
                "tangential_N": float(match.group("t")),
                "clearance_M": float(match.group("clearance")),
                "slip_M": float(match.group("slip")),
                "dissipation_J": float(match.group("diss")),
            }
    return records


def uniaxial_series(E, nu, sy, H, stresses, length, elastic_only=False):
    """Exact uniaxial plane-stress response under prescribed axial stresses.

    E, nu, sy, H, stresses, length are Fractions. Returns a list of
    (stress, p, eps_axial, eps_transverse) in Fractions.
    """
    E, nu, sy, H = Fraction(E), Fraction(nu), Fraction(sy), Fraction(H)
    p = Fraction(0)
    out = []
    for stress in stresses:
        stress = Fraction(stress)
        if not elastic_only and H > 0 and stress > sy + H * p:
            p = (stress - sy) / H
        elif not elastic_only and H == 0 and stress > sy + H * p:
            raise ValueError("no static solution for perfectly plastic hardening")
        eps_axial = stress / E + p
        eps_trans = -nu * stress / E - p / 2
        out.append((stress, p, eps_axial, eps_trans))
    return out


def two_material_series_reference(E, nu, sy_a, sy_b, H, fractions, peak_fraction,
                                  elastic_only=False):
    """Exact two-zone series solution for the bow-tie strip, in Fractions.

    Both zones have the same length and cross-section; the axial stress is
    uniform in both, while each zone follows its own uniaxial law
    eps = sigma/E + p, p = max(previous p, (sigma - sy)/H). Displacement
    control prescribes the average strain fractions*peak_strain.
    """
    def as_fraction(value):
        return value if isinstance(value, Fraction) else Fraction(str(value))
    E, nu, sy_a, sy_b, H = map(as_fraction, (E, nu, sy_a, sy_b, H))
    peak_strain = as_fraction(peak_fraction)
    p_a = Fraction(0)
    p_b = Fraction(0)
    out = []

    def stress_for(total_strain, p_a0, p_b0):
        # Piecewise linear solve in sigma, including active-set checks.
        # Candidate states: both elastic; A plastic; both plastic.
        candidates = []
        sigma = E * (total_strain - (p_a0 + p_b0) / 2)
        candidates.append((sigma, p_a0, p_b0))
        if H > 0:
            sigma = ((total_strain - p_b0 / 2) + sy_a / (2 * H)) / (
                Fraction(1) / E + Fraction(1) / (2 * H))
            p_a_new = (sigma - sy_a) / H
            if p_a_new > p_a0 and sigma <= sy_b + H * p_b0:
                candidates.append((sigma, p_a_new, p_b0))
            sigma = (total_strain + (sy_a + sy_b) / (2 * H)) / (
                Fraction(1) / E + Fraction(1) / H)
            p_a_new = (sigma - sy_a) / H
            p_b_new = (sigma - sy_b) / H
            if p_a_new > p_a0 and p_b_new > p_b0:
                candidates.append((sigma, p_a_new, p_b_new))
        for sigma, pa, pb in candidates:
            eps_a = sigma / E + pa
            eps_b = sigma / E + pb
            if (eps_a + eps_b) / 2 == total_strain:
                ok = True
                if sigma > sy_a + H * pa: ok = False
                if sigma > sy_b + H * pb: ok = False
                if pa < p_a0 or pb < p_b0: ok = False
                if ok:
                    return sigma, pa, pb
        raise ValueError("no series state")

    peak_stress = None
    for fraction in fractions:
        fraction = Fraction(fraction)
        total = fraction * peak_strain
        stress, p_a, p_b = stress_for(total, p_a, p_b)
        peak_stress = stress
        out.append((fraction, total, stress, p_a, p_b,
                    stress / E + p_a, stress / E + p_b))
    return out


class Elastoplasticity(Base):
    E, NU, T = 1000.0, 0.3, 0.1

    def solve_plastic(self, text, options=()):
        result = run(text, options)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, elements, info = parse(result.stdout)
        return out, elements, info, result

    def vertical_strip(self, width=0.2, length=1.0, nx=2, ny=4,
                       sy=100.0, hardening=1000.0, fractions=None,
                       top_force=None, top_disp=None, e=None, nu=None, t=None,
                       plastic_elements=None):
        e = self.E if e is None else e
        nu = self.NU if nu is None else nu
        t = self.T if t is None else t
        nodes, elements = grid(nx, ny, width, length)
        bottom = list(range(nx + 1))
        top = [ny * (nx + 1) + i for i in range(nx + 1)]
        fixes = {(n, 1): 0.0 for n in bottom}
        fixes[(0, 0)] = 0.0
        forces = {}
        if top_disp is not None:
            for n in top:
                fixes[(n, 1)] = top_disp
        if top_force is not None:
            for index, n in enumerate(top):
                share = 0.5 if index in (0, nx) else 1.0
                forces[(n, 1)] = top_force * share / nx
        return model_text(nodes, elements, fixes, forces, e, nu, t,
                          plastic=(sy, hardening), fractions=fractions,
                          plastic_elements=plastic_elements)

    def test_homogeneous_uniaxial_strip_analytic_curve_and_residual(self):
        E, nu, sy, H, t, width, length = (Fraction(1000), Fraction(3, 10),
                                          Fraction(100), Fraction(1000),
                                          Fraction(1, 10), Fraction(1, 5),
                                          Fraction(1))
        area = t * width
        fractions = [Fraction("0.5"), Fraction("1.0"), Fraction("1.15"),
                     Fraction("1.3"), Fraction("1.0"), Fraction("0.0")]
        stress_fractions = [f * sy for f in fractions]
        reference = uniaxial_series(E, nu, sy, H, stress_fractions, length)
        # Full force at fraction 1 corresponds to sxx = sy = 100 Pa.
        top_force = float(sy * area)
        full = self.vertical_strip(width=float(width), length=float(length),
                                   sy=float(sy), hardening=float(H),
                                   fractions=[float(f) for f in fractions],
                                   top_force=top_force)

        def final_state(prefix):
            text = self.vertical_strip(width=float(width), length=float(length),
                                       sy=float(sy), hardening=float(H),
                                       fractions=[float(f) for f in prefix],
                                       top_force=top_force)
            out, elements, info, result = self.solve_plastic(text)
            stderr = parse_fraction_diagnostics(result.stderr)
            for f in prefix:
                self.assertIn(float(f), stderr)
                self.assertEqual(stderr[float(f)]["newton"] >= 0, True)
                self.assertLessEqual(stderr[float(f)]["accepted"], 1e-8)
            return out, elements, info, stderr

        # Elastic slope E: force / displacement before yield.
        elastic_out, _, _, _ = final_state([Fraction("0.5")])
        # Use averages over all top nodes instead of fixed node count.
        top_nodes = [j for j in range(len(elastic_out))
                     if abs(elastic_out[j][1] - float(length)) < 1e-12]
        bottom_nodes = [j for j in range(len(elastic_out))
                        if abs(elastic_out[j][1]) < 1e-12]
        u_top_half = sum(elastic_out[n][3] for n in top_nodes) / len(top_nodes)
        want_u = float(reference[0][2] * length)
        self.close(u_top_half, want_u, want_u, 1e-9)
        measured_force = -sum(elastic_out[n][5] for n in bottom_nodes)
        want_force = float(reference[0][0] * area)
        self.close(measured_force, want_force, want_force, 1e-8)
        slope = measured_force / u_top_half
        want_slope = float(E) * float(t * width) / float(length)
        self.close(slope, want_slope, want_slope, 1e-8)

        # Yield exactly at syy = sy: at fraction 1.0 the axial stress equals
        # sy and the strip is still at the elastic line (p = 0).
        yield_out, yield_elements, _, _ = final_state(
            [Fraction("0.5"), Fraction("1.0")])
        for row in yield_elements:
            self.close(row[1], float(sy), float(sy), 1e-7)
            self.close(row[0], 0.0, float(sy), 1e-7)
            self.close(row[2], 0.0, float(sy), 1e-7)
        top_yield = [yield_out[n][3] for n in top_nodes]
        for value in top_yield:
            self.close(value, float(sy / E * length), float(sy / E * length), 1e-8)

        # Post-yield uniaxial tangent E*H/(E+H) from the force-displacement
        # curve between two fractions past yield.
        _, _, _, _ = final_state(fractions[:3])  # peak before yield check
        peak1_out, peak1_elements, _, _ = final_state(
            [Fraction("0.5"), Fraction("1.0"), Fraction("1.15")])
        peak2_out, peak2_elements, _, _ = final_state(fractions[:4])
        top1 = [peak1_out[j][3] for j in top_nodes]
        top2 = [peak2_out[j][3] for j in top_nodes]
        u1 = sum(top1) / len(top1)
        u2 = sum(top2) / len(top2)
        f1 = sum(peak1_out[n][4 + 1] for n in range(len(peak1_out))
                 if abs(peak1_out[n][0]) < 1e-12 and abs(peak1_out[n][1]) < 1e-12)
        # Reaction at bottom nodes is printed on the bottom nodes; sum ry there.
        bottom_nodes = [n for n in range(len(peak1_out))
                        if abs(peak1_out[n][1]) < 1e-12]
        f1 = sum(peak1_out[n][5] for n in bottom_nodes)
        f2 = sum(peak2_out[n][5] for n in bottom_nodes)
        tangent = ((f1 - f2) / (u2 - u1))
        want_tangent = float(E * H / (E + H)) * float(t * width) / float(length)
        self.close(tangent, want_tangent, want_tangent, 1e-6)

        # Lateral plastic strain is -p/2 at the peak: subtract the elastic
        # lateral strain -nu*sigma/E from the measured transverse strain.
        peak_ref = reference[3]  # fraction 1.3
        sigma_ref, p_last, eps_ax, eps_tr = [float(v) for v in peak_ref]
        peak_out, peak_elements, _, _ = final_state(fractions[:4])
        top_x_peak = [peak_out[n][2] for n in top_nodes]
        # All left-bottom x is zero; the transverse strain is ux/width at a
        # side node; use the top-right node's ux (outer corner) / width.
        right_top = max(top_nodes, key=lambda n: peak_out[n][0])
        eps_x_measured = peak_out[right_top][2] / float(width)
        plastic_lateral = eps_x_measured - (-float(nu) * sigma_ref / float(E))
        self.close(plastic_lateral, -p_last / 2.0, p_last / 2.0, 1e-6)
        for row in peak_elements:
            self.close(row[1], sigma_ref, float(sy), 1e-7)

        # Unload to zero force: residual axial strain p_last, transverse -p_last/2.
        out, elements, info, result = self.solve_plastic(full)
        top_final = [out[n][3] for n in top_nodes]
        for value in top_final:
            self.close(value, p_last * float(length), p_last * float(length), 1e-7)
        right_top = max(top_nodes, key=lambda n: out[n][0])
        self.close(out[right_top][2] / float(width), -p_last / 2.0, p_last / 2.0, 1e-6)
        for row in elements:
            self.close(row[0], 0.0, float(sy), 1e-6)
            self.close(row[1], 0.0, float(sy), 1e-6)
            self.close(row[2], 0.0, float(sy), 1e-6)
        for value in info["equilibrium"]:
            self.close(value, 0.0, float(sy * t * width), 1e-6)

    def test_two_material_bowtie_series_displacement_control(self):
        # Two T3 triangles share one mid-height interface node. Each triangle
        # carries a uniform uniaxial stress sigma_xx; lateral contraction at
        # the shared mid-height node is compatible for both zones even when
        # their plastic lateral strains differ. Zone A: sy=100, Zone B: sy=300.
        # Exact peak strain 0.20 at fraction 1, H=2000, E=1000:
        # total strain = sigma/E + p/2; for p=0.04 sigma=180, strain=0.20.
        E, nu = 1000.0, 0.3
        t, height = 0.1, 0.2
        sy_a, sy_b, H = 100.0, 300.0, 2000.0
        peak_disp = 0.2
        fractions = ["0.4", "0.8", "1.0", "0.1"]
        nodes = [(0.0, 0.0), (0.0, height), (0.5, height / 2.0),
                 (1.0, 0.0), (1.0, height)]
        elements = [(0, 1, 2), (2, 3, 4)]
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0,
                 (3, 0): peak_disp, (4, 0): peak_disp}
        text = model_text(nodes, elements, fixes, {}, E, nu, t,
                          plastic=(sy_a, H),
                          plastic_elements={1: (sy_b, H)},
                          fractions=[float(f) for f in fractions])
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, out_elements, info = parse(result.stdout)
        diag = parse_fraction_diagnostics(result.stderr)
        self.assertEqual(set(diag), {float(f) for f in fractions})
        for value in info["equilibrium"]:
            self.close(value, 0.0, 10.0, 1e-6)
        # Exact reference by Fractions, with the piecewise series solve.
        frac_vals = [Fraction(f) for f in fractions]
        ref = two_material_series_reference(E, nu, sy_a, sy_b, H,
                                            frac_vals, Fraction(str(peak_disp)))
        peak_ref = ref[2]  # fraction 1.0
        final_ref = ref[3] # fraction 0.1 unloads to zero stress
        sigma_peak = peak_ref[2]
        p_a_peak = peak_ref[3]
        p_b_peak = peak_ref[4]
        self.assertEqual(p_b_peak, 0)
        self.assertEqual(final_ref[2], 0)
        self.assertEqual(final_ref[3], p_a_peak)
        self.assertEqual(final_ref[4], p_b_peak)
        # Fraction 0.8 beyond the first yield and fraction 1.0 peak are
        # checked by running the prefixes up to them.
        for prefix_len, expected in ((2, ref[1]), (3, ref[2])):
            prefix_text = model_text(nodes, elements, fixes, {}, E, nu, t,
                                     plastic=(sy_a, H),
                                     plastic_elements={1: (sy_b, H)},
                                     fractions=[float(f) for f in fractions[:prefix_len]])
            prefix_result = run(prefix_text)
            self.assertEqual(prefix_result.returncode, 0, prefix_result.stderr)
            prefix_out, prefix_elements, _ = parse(prefix_result.stdout)
            sigma = float(expected[2])
            for row in prefix_elements:
                self.close(row[0], sigma, sigma, 1e-7)
                self.close(row[1], 0.0, sigma, 1e-7)
                self.close(row[2], 0.0, sigma, 1e-7)
            # The shared mid-height interface node carries no external load.
            self.close(prefix_out[2][4], 0.0, 2.0, 1e-6)
            self.close(prefix_out[2][5], 0.0, 2.0, 1e-6)
            # Uniform uniaxial stress over the bow-tie cross-section carries
            # axial force F = t * height * sigma / 2.
            axial = t * height * sigma / 2.0
            left_rx = prefix_out[0][4] + prefix_out[1][4]
            right_rx = prefix_out[3][4] + prefix_out[4][4]
            self.close(left_rx, -axial, axial, 1e-6)
            self.close(right_rx, axial, axial, 1e-6)
            right_x = prefix_out[3][2]
            self.close(right_x, float(expected[1]), float(expected[1]), 1e-7)
        # Final residual elongation after unloading to zero force.
        right = [3, 4]
        for n in right:
            self.close(out[n][2], float(final_ref[1]), float(final_ref[1]), 1e-7)
        for row in out_elements:
            self.close(row[0], 0.0, float(sigma_peak), 1e-6)
            self.close(row[1], 0.0, float(sigma_peak), 1e-6)
            self.close(row[2], 0.0, float(sigma_peak), 1e-6)
        # Plastic zone slope E*H/(E+H) between fractions 0.8 and 1.0:
        # total strain increment / stress increment = 0.5*(1/E_t + 1/E).
        r08 = ref[1]
        dstrain = ref[2][1] - r08[1]
        dsigma = ref[2][2] - r08[2]
        Et = Fraction(E) * Fraction(H) / (Fraction(E) + Fraction(H))
        self.assertEqual(dsigma / dstrain,
                         Fraction(2) / (Fraction(1) / Et + Fraction(1) / Fraction(E)))

    def test_newton_quadratic_convergence(self):
        # Horizontal uniaxial strip, fraction 0.7 past yield, E=1000, sy=100,
        # H=100. Residuals come from the per-iteration stderr diagnostics.
        nx, ny, W, Height = 4, 2, 1.0, 0.2
        E, nu, sy, H, t = 1000.0, 0.3, 100.0, 100.0, 0.1
        nodes, elements = grid(nx, ny, W, Height)
        fixes = {(j * (nx + 1), 0): 0.0 for j in range(ny + 1)}
        fixes[(0, 1)] = 0.0
        for j in range(ny + 1):
            fixes[(j * (nx + 1) + nx, 0)] = 0.2
        text = model_text(nodes, elements, fixes, {}, E, nu, t,
                          plastic=(sy, H), fractions=[0.7])
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        residuals = [value for _, value in
                     parse_fraction_diagnostics(result.stderr)[0.7]["iterations"]]
        usable = [value for value in residuals if value > 1e-15]
        self.assertGreaterEqual(len(usable), 5)
        orders = []
        for k in range(1, len(usable) - 1):
            e0, e1, e2 = usable[k - 1], usable[k], usable[k + 1]
            if e0 > e1 > e2 > 0.0:
                orders.append(math.log(e1 / e2) / math.log(e0 / e1))
        self.assertGreaterEqual(len(orders), 3, residuals)
        strong = sum(1 for value in orders[-3:] if value >= 1.9)
        self.assertEqual(strong, 3, orders)

    def test_solver_line_reports_accepted_newton_residual(self):
        # The `# solver` line carries the accepted relative residual of the
        # final fraction, not a placeholder zero. It must equal the stderr
        # summary of that fraction and be nonzero on a plastic case.
        nx, ny, W, Height = 4, 2, 1.0, 0.2
        E, nu, sy, H, t = 1000.0, 0.3, 100.0, 100.0, 0.1
        nodes, elements = grid(nx, ny, W, Height)
        fixes = {(j * (nx + 1), 0): 0.0 for j in range(ny + 1)}
        fixes[(0, 1)] = 0.0
        for j in range(ny + 1):
            fixes[(j * (nx + 1) + nx, 0)] = 0.2
        text = model_text(nodes, elements, fixes, {}, E, nu, t,
                          plastic=(sy, H), fractions=[0.7])
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        _, _, info = parse(result.stdout)
        accepted = parse_fraction_diagnostics(result.stderr)[0.7]["accepted"]
        self.assertGreater(accepted, 0.0)
        self.assertEqual(info["residual"], accepted)

    def test_fraction_summary_reports_driven_reaction_resultants(self):
        # The stderr summary reports the sum of reactions on the driven
        # prescribed dofs (non-zero prescribed value before fraction scaling),
        # computed like the equilibrium line. For a strip held at x=0 and
        # driven at x=L it is the axial force sigma_xx * A on the driven edge,
        # at every fraction, in both nonlinear and linear-fraction paths.
        nx, ny, W, Height = 4, 2, 1.0, 0.2
        E, nu, sy, H, t = 1000.0, 0.3, 100.0, 1000.0, 0.1
        area = t * Height
        nodes, elements = grid(nx, ny, W, Height)
        fixes = {(j * (nx + 1), 0): 0.0 for j in range(ny + 1)}
        fixes[(0, 1)] = 0.0
        for j in range(ny + 1):
            fixes[(j * (nx + 1) + nx, 0)] = 0.2
        fractions = [0.5, 1.0]
        text = model_text(nodes, elements, fixes, {}, E, nu, t,
                          plastic=(sy, H), fractions=fractions)
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        summaries = [line for line in result.stderr.splitlines()
                     if "newton iterations" in line]
        self.assertEqual(len(summaries), len(fractions), result.stderr)
        pattern = re.compile(
            r"^# fraction (\S+): newton iterations (\d+) "
            r"accepted_residual_norm (\S+) sum_rx_N (\S+) sum_fy_N (\S+)$")
        self.assertTrue(all(pattern.match(line) for line in summaries), summaries)
        diag = parse_fraction_diagnostics(result.stderr)
        # Uniaxial plane-stress exact stress: at 0.5 the strip is at the yield
        # threshold (sigma = 100 Pa); at 1.0, p = (E*0.2 - sy)/(E + H) and
        # sigma = sy + H p.
        stresses = [sy, sy + H * (E * 0.2 - sy) / (E + H)]
        for fraction, stress in zip(fractions, stresses):
            want = stress * area
            self.close(diag[fraction]["sum_rx_N"], want, want, 1e-9)
            self.assertEqual(diag[fraction]["sum_fy_N"], 0.0)
        # The final stdout reactions on the driven edge agree with the final
        # summary line.
        out, _, info = parse(result.stdout)
        right = [j * (nx + 1) + nx for j in range(ny + 1)]
        right_rx = sum(out[n][4] for n in right)
        self.close(diag[1.0]["sum_rx_N"], right_rx, abs(right_rx), 1e-12)
        # The linear-fraction path uses the same summary fields.
        linear = model_text(nodes, elements, fixes, {}, E, nu, t,
                            fractions=[0.5, 0.25])
        linear_result = run(linear)
        self.assertEqual(linear_result.returncode, 0, linear_result.stderr)
        linear_summaries = [line for line in linear_result.stderr.splitlines()
                            if "newton iterations" in line]
        self.assertEqual(len(linear_summaries), 2, linear_result.stderr)
        self.assertTrue(all(pattern.match(line) for line in linear_summaries))
        linear_diag = parse_fraction_diagnostics(linear_result.stderr)
        for fraction in (0.5, 0.25):
            self.assertEqual(linear_diag[fraction]["newton"], 0)
            self.assertEqual(linear_diag[fraction]["sum_fy_N"], 0.0)
            strain = 0.2 * fraction
            want = E * strain * area
            self.close(linear_diag[fraction]["sum_rx_N"], want, want, 1e-9)

    def test_factor_bytes_resets_per_fraction(self):
        # A direct-method factor belongs to the fraction that built it: a
        # fraction that never assembles a tangent reports factor_bytes 0.
        # A repeated fraction now runs one noise-chase correction before the
        # stall relief, so the uncorrected case is the zero-target snap of a
        # virgin model (review round 3 redesign); it must report zero.
        nx, ny, W, Height = 4, 2, 1.0, 0.2
        E, nu, sy, H, t = 1000.0, 0.3, 100.0, 100.0, 0.1
        nodes, elements = grid(nx, ny, W, Height)
        fixes = {(j * (nx + 1), 0): 0.0 for j in range(ny + 1)}
        fixes[(0, 1)] = 0.0
        for j in range(ny + 1):
            fixes[(j * (nx + 1) + nx, 0)] = 0.0
        text = model_text(nodes, elements, fixes, {}, E, nu, t,
                          plastic=(sy, H), fractions=[1.0, 0.0])
        result = run(text, options=("--direct",))
        self.assertEqual(result.returncode, 0, result.stderr)
        solver = [line for line in result.stdout.splitlines()
                  if line.startswith("# solver")][0]
        self.assertTrue(solver.endswith("factor_bytes 0"), solver)

    def test_prescribed_transverse_shear_imbalance_is_resolved(self):
        # Review round 3, plane twin of the solid regression: a tiny
        # prescribed transverse displacement drives a genuine shear
        # imbalance on the force-free dof; the chase must recover
        # ux = -3.6e-17 m instead of accepting noise at iteration 0.
        text = ("thickness 1.0\n"
                "material 100000000000.0 0.0\n"
                "plastic 100000000.0 25000000000.0\n"
                "node 1 0 0\n"
                "node 2 1 0\n"
                "node 3 0 1\n"
                "element 1 1 2 3\n"
                "fix 1 x 0\n"
                "fix 1 y 0\n"
                "fix 2 x 0.0035\n"
                "fix 2 y 3.6e-17\n"
                "fix 3 y -0.001\n"
                "fractions 1.0\n")
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, elements, info = parse(result.stdout)
        self.assertGreaterEqual(info["iterations"], 1, result.stderr)
        self.assertAlmostEqual(rows[2][2], -3.6e-17, delta=1e-30)
        self.assertAlmostEqual(rows[2][4], 0.0, delta=1e-15)  # free reaction

    def test_genuine_component_beside_stalled_component_is_resolved(self):
        # Review round 4, plane twin: a disconnected noise-stalled element
        # must not block the exact resolution of the other component's
        # prescribed transverse shear. The stalled one may use the full
        # 50-iteration cap before its noise relief; the genuine dof must
        # land on its exact value regardless.
        text = ("thickness 1.0\n"
                "material 100000000000.0 0.0\n"
                "plastic 100000000.0 25000000000.0\n"
                "node 1 0 0\n"
                "node 2 1 0\n"
                "node 3 0 1\n"
                "element 1 1 2 3\n"
                "fix 1 x 0\n"
                "fix 1 y 0.0009999999999999744\n"
                "fix 2 x 0.003499999999999936\n"
                "fix 2 y 0.0009999999999999744\n"
                "fix 3 x 0.0\n"
                "node 4 3 0\n"
                "node 5 4 0\n"
                "node 6 3 1\n"
                "element 2 4 5 6\n"
                "fix 4 x 0\n"
                "fix 4 y 0\n"
                "fix 5 x 0.0035\n"
                "fix 5 y 3.6e-17\n"
                "fix 6 y -0.001\n"
                "fractions 1.0\n")
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, elements, info = parse(result.stdout)
        self.assertAlmostEqual(rows[5][2], -3.6e-17, delta=1e-30)
        self.assertAlmostEqual(rows[5][4], 0.0, delta=1e-15)  # free reaction

    def test_slow_genuine_chase_and_noise_neighbor_converge(self):
        # Review round 5, plane twin: the step criterion is the absolute
        # free-residual norm, so a noise-stalled disconnected element never
        # vetoes the resolution of the other component's genuine shear.
        text = ("thickness 1.0\n"
                "material 100000000000.0 0.0\n"
                "plastic 100000000.0 25000000000.0\n"
                "node 1 0 0\n"
                "node 2 1 0\n"
                "node 3 0 1\n"
                "element 1 1 2 3\n"
                "fix 1 x 0\n"
                "fix 1 y 0.001\n"
                "fix 2 x 0.0035\n"
                "fix 2 y 0.001\n"
                "fix 3 x 0.0\n"
                "node 4 3 0\n"
                "node 5 4 0\n"
                "node 6 3 1\n"
                "element 2 4 5 6\n"
                "fix 4 x 0\n"
                "fix 4 y 0\n"
                "fix 5 x 0.0035\n"
                "fix 5 y 0.001\n"
                "fix 6 y -0.001\n"
                "fractions 1.0\n")
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, elements, info = parse(result.stdout)
        self.assertAlmostEqual(rows[5][2], -0.001, delta=1e-15)
        self.assertAlmostEqual(rows[5][4], 0.0, delta=1e-15)

    def test_strip_unloading_stalls_before_newton_cap(self):
        result = run((ROOT / "examples" / "plastic_strip.txt").read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        counts = [int(x) for x in re.findall(r"newton iterations (\d+)", result.stderr)]
        self.assertEqual(len(counts), 4)
        self.assertLess(max(counts), 50)
        nodes, elements, _ = parse(result.stdout)
        for x, y, ux, uy, rx, ry in nodes:
            self.assertAlmostEqual(uy, -0.0008 * y, delta=1e-14)
        for stresses in elements:
            self.assertAlmostEqual(stresses[0], -1.6e8, delta=1e-4)

    def test_plastic_unloading_balance_is_translation_invariant(self):
        # Uniaxial strain 0.00349, reverse yield on unloading, then reload.
        # With supports on y=0 only tiny shear terms enter the z moment.
        for y in (0, 1):
            nodes = [(0, y), (1, y), (0, y + 1)]
            fixes = {(0, 0): 1e-5, (0, 1): 0, (1, 0): 0.0035, (1, 1): 0}
            for path, stress in (([1, 0], -159.68e6), ([1, 0, 1], 165.608e6)):
                text = model_text(nodes, [(0, 1, 2)], fixes, {}, 1e11, 0.0, 1.0,
                                  plastic=(1e8, 2.5e10), fractions=path)
                for options in ((), ("--direct",)):
                    with self.subTest(y=y, path=path, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        _, elements, info = parse(result.stdout)
                        self.assertAlmostEqual(elements[0][0], stress, delta=1e-4)
                        self.assertLess(max(map(abs, info["equilibrium"])), 1e-5)

    def test_tiny_shear_beside_roundoff_on_same_node(self):
        # Both x and y are free at node 3. Roundoff in the normal
        # equation can dominate the entire component even after x solves.
        prescribed = """thickness 1.0
material 100000000000.0 0.0
plastic 100000000.0 25000000000.0
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 x 1e-22
fix 1 y 0.0009999999999999744
fix 2 x 0.003499999999999936
fix 2 y 0.0009999999999999744
"""
        forced = prescribed.replace("x 1e-22", "x 0") + "force 3 x 1e-12\n"
        for text, expected in ((prescribed, 1e-22), (forced, 1.2e-22)):
            for options in ((), ("--direct",)):
                with self.subTest(expected=expected, options=options):
                    result = run(text + "fractions 1.0\n", options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows, _, info = parse(result.stdout)
                    self.assertAlmostEqual(rows[2][2], expected, delta=1e-34)
                    self.assertGreater(info["iterations"], 0)

    def test_converged_component_does_not_block_plastic_shear(self):
        # The translated first element fluctuates at roundoff while the
        # second crosses yield. Zero shear requires ux = -uy at its tip.
        text = """thickness 1.0
material 100000000000.0 0.0
plastic 100000000.0 1000000000.0
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 x 0.0328125
fix 1 y 0
fix 2 x 0.0328125
fix 2 y 4.687500000003088e-06
fix 3 y 0
node 4 3 0
node 5 4 0
node 6 3 1
element 2 4 5 6
fix 4 x 0
fix 4 y 0
fix 5 x 0.001
fix 5 y 0.008
fix 6 y 0.0
fractions 1.0
"""
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows, _, info = parse(result.stdout)
                self.assertAlmostEqual(rows[5][2], -0.008, delta=1e-15)
                self.assertLess(info["iterations"], 50)
                trace = [int(x) for x in re.findall(r": iteration (\d+) residual_norm", result.stderr)]
                self.assertEqual(trace, list(range(info["iterations"] + 1)))

    def test_genuine_action_below_neighbor_noise_is_resolved(self):
        # Review round 6, plane twin: prescribed and force-controlled tiny
        # actions below the neighbor component's rounding residual must
        # resolve exactly; the step criterion is per component.
        text = ("thickness 1.0\n"
                "material 100000000000.0 0.0\n"
                "plastic 100000000.0 25000000000.0\n"
                "node 1 0 0\n"
                "node 2 1 0\n"
                "node 3 0 1\n"
                "element 1 1 2 3\n"
                "fix 1 x 0\n"
                "fix 1 y 0.0009999999999999744\n"
                "fix 2 x 0.003499999999999936\n"
                "fix 2 y 0.0009999999999999744\n"
                "fix 3 x 0.0\n"
                "node 4 3 0\n"
                "node 5 4 0\n"
                "node 6 3 1\n"
                "element 2 4 5 6\n"
                "fix 4 x 0\n"
                "fix 4 y 0\n"
                "fix 5 x 0.0035\n"
                "fix 5 y 1e-22\n"
                "fix 6 y -0.001\n"
                "fractions 1.0\n")
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, elements, info = parse(result.stdout)
        self.assertAlmostEqual(rows[5][2], -1e-22, delta=1e-35)
        self.assertAlmostEqual(rows[5][4], 0.0, delta=1e-15)

        forced = text.replace("fix 5 y 1e-22\n", "fix 5 y 0\n")
        forced = forced.replace("fix 6 y -0.001\n", "fix 6 y -0.001\nforce 6 x 1e-12\n")
        result = run(forced)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, elements, info = parse(result.stdout)
        self.assertAlmostEqual(rows[5][2], 1.2e-22, delta=1e-34)
        self.assertAlmostEqual(rows[5][4], 0.0, delta=1e-15)

    def test_force_control_perfect_plastic_limit_fails_cleanly(self):
        # Perfectly plastic strip (H=0) pulled by twice its limit load: no
        # static solution exists. Exit 1, empty stdout, fraction and iteration
        # named on stderr.
        nx, ny, W, Height = 4, 2, 1.0, 0.2
        E, nu, sy, t = 1000.0, 0.3, 100.0, 0.1
        nodes, elements = grid(nx, ny, W, Height)
        fixes = {(j * (nx + 1), 0): 0.0 for j in range(ny + 1)}
        fixes[(0, 1)] = 0.0
        limit = sy * t * Height
        forces = {}
        for j in range(ny + 1):
            node = j * (nx + 1) + nx
            share = 0.5 if j in (0, ny) else 1.0
            forces[(node, 0)] = 2.0 * limit * share / ny
        text = model_text(nodes, elements, fixes, forces, E, nu, t,
                          plastic=(sy, 0.0), fractions=[1.0])
        result = run(text)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("fraction 1.0", result.stderr)
        self.assertIn("iteration", result.stderr)

    def test_small_load_beside_equilibrated_load_is_not_lost(self):
        # A genuine load far below the force terms of another free dof in the
        # same connected component must still be equilibrated (pinned by the
        # 3D suite with the counter-review's exact models; this 2D case pins
        # the same behavior in the plane solver). Triangle past yield, big
        # load on one free dof, shear 1e-8 N on the other.
        for shift in (0.0, -1.0):
            with self.subTest(shift=shift):
                nodes = [(0.0 + shift, 1.0 + shift), (1.0 + shift, 1.0 + shift),
                         (0.5 + shift, 2.0 + shift)]
                fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0035, (2, 1): -0.001}
                forces = {(1, 1): 2.5e7, (2, 0): 1e-08}
                text = model_text(nodes, [(0, 1, 2)], fixes, forces,
                                  1e11, 0.0, 1.0, plastic=(1e8, 2.5e10),
                                  fractions=[1.0])
                result = run(text)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows, elements, info = parse(result.stdout)
                self.assertGreaterEqual(info["iterations"], 1, result.stderr)
                # The small dof's equation is stiff and starts with a large
                # imbalance of its own, so its guarantee is the relative one:
                # its residual must sit within 1e-13 of that initial scale.
                self.assertLessEqual(abs(rows[2][4]), 14124842.0 * 1e-13)
                self.assertGreater(abs(elements[0][2]), 1e-9)  # shear responds

    def test_plastic_statement_rejections(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        elements = [(0, 1, 2)]
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
        base = model_text(nodes, elements, fixes, {(1, 0): 1.0},
                          1000.0, 0.3, 0.1)
        good = base + "plastic 100 100\nfractions 0.5 1\n"
        self.assertEqual(run(good).returncode, 0)
        bad = [
            (base + "plastic 100 100\nplastic 100 100\n", "given twice"),
            (base + "plastic 0 100\n", "sy must be greater than zero"),
            (base + "plastic -1 100\n", "sy must be greater than zero"),
            (base + "plastic 100 -1\n", "H must be non-negative"),
            (base + "plastic nan 100\n", "not finite"),
            (base + "plastic 100 inf\n", "not finite"),
            (base + "plastic 100\n", "expected: plastic sy_Pa H_Pa"),
            (base + "plastic 100 100 2\n", "expected: plastic sy_Pa H_Pa"),
            (base + "plastic_element 1 100 100\n", "requires a 'plastic' line"),
            (base + "plastic 100 100\nplastic_element 1 100\n",
             "expected: plastic_element id sy_Pa H_Pa"),
            (base + "plastic 100 100\nplastic_element 1 0 100\n",
             "sy must be greater than zero"),
            (base + "plastic 100 100\nplastic_element 1 100 -1\n",
             "H must be non-negative"),
            (base + "plastic 100 100\nplastic_element 1 nan 100\n", "not finite"),
            (base + "plastic 100 100\nplastic_element 3 100 100\n",
             "element does not exist"),
            (base + "plastic 100 100\nplastic_element 0 100 100\n",
             "start at 1"),
            (base + "plastic 100 100\nplastic_element x 100 100\n",
             "positive integer"),
            (base + "plastic 100 100\nplastic_element 1 100 100\n"
                   "plastic_element 1 200 200\n", "given twice"),
            (base + "plastic 100 100\nfractions\n", "expected: fractions"),
            (base + "plastic 100 100\nfractions -0.1\n", "non-negative"),
            (base + "plastic 100 100\nfractions 1 nan\n", "not finite"),
            (base + "plastic 100 100\nfractions 1 inf\n", "not finite"),
            (base + "plastic 100 100\nfractions nope\n", "not a number"),
            (base + "plastic 100 100\nfractions 1\nfractions 2\n", "given twice"),
        ]
        for text, message in bad:
            with self.subTest(message=message):
                result = run(text)
                self.assertEqual((result.returncode, result.stdout), (2, ""), result.stderr)
                self.assertIn(message, result.stderr)

    def test_free_residual_equilibrium_at_every_accepted_fraction(self):
        # Recompute the free residual from the printed stresses and external
        # forces at each prefix fraction of the homogeneous strip.
        fractions = ["0.5", "1.0", "1.3", "0.0"]
        E, nu, sy, H, t, width, length = 1000.0, 0.3, 100.0, 1000.0, 0.1, 0.2, 1.0
        top_force = sy * t * width
        nodes, elements = grid(2, 4, width, length)

        bottom = list(range(3))
        top = [12, 13, 14]
        forces = {(n, 1): top_force * (0.5 if n in (top[0], top[-1]) else 1.0) / 2
                  for n in top}
        fixes = {(n, 1): 0.0 for n in bottom}
        fixes[(0, 0)] = 0.0
        for index in range(1, len(fractions) + 1):
            prefix = [float(Fraction(f)) for f in fractions[:index]]
            text = model_text(nodes, elements, fixes, forces, E, nu, t,
                              plastic=(sy, H), fractions=prefix)
            result = run(text)
            self.assertEqual(result.returncode, 0, result.stderr)
            out, out_elements, info = parse(result.stdout)
            diag = parse_fraction_diagnostics(result.stderr)
            self.assertLessEqual(diag[prefix[-1]]["accepted"], 1e-8)
            # Independent internal nodal forces from printed constant stresses.
            internal = [[0.0, 0.0] for _ in nodes]
            for tri, stress in zip(elements, out_elements):
                (x1, y1), (x2, y2), (x3, y3) = (nodes[i] for i in tri)
                det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
                area = abs(det) / 2.0
                grad = [((y2 - y3) / det, (x3 - x2) / det),
                        ((y3 - y1) / det, (x1 - x3) / det),
                        ((y1 - y2) / det, (x2 - x1) / det)]
                sxx, syy, sxy = stress[:3]
                for (gx, gy), node in zip(grad, tri):
                    internal[node][0] += t * area * (gx * sxx + gy * sxy)
                    internal[node][1] += t * area * (gy * syy + gx * sxy)
            scale = max(abs(stress[0]) for stress in out_elements) * t * width + top_force
            for n, (x, y) in enumerate(nodes):
                for axis in (0, 1):
                    applied = forces.get((n, axis), 0.0) * prefix[-1]
                    residual = internal[n][axis] - applied
                    if (n, axis) in fixes:
                        self.close(out[n][4 + axis], residual, scale, 1e-6)
                    else:
                        self.close(residual, 0.0, scale, 1e-6)
            for value in info["equilibrium"]:
                self.close(value, 0.0, scale, 1e-6)

    def test_linear_fractions_final_output_is_byte_identical(self):
        nx, ny, W, Height = 4, 2, 1.0, 0.5
        E, nu, t = 210e9, 0.3, 0.01
        nodes, elements = grid(nx, ny, W, Height, distort=0.15)
        fixes = {(j * (nx + 1), a): 0.0 for j in range(ny + 1) for a in (0, 1)}
        forces = {(ny * (nx + 1) + nx, 1): -1000.0,
                  (ny * (nx + 1) + nx, 0): 250.0}
        base = model_text(nodes, elements, fixes, forces, E, nu, t)
        split = model_text(nodes, elements, fixes, forces, E, nu, t,
                           fractions=[0.5, 1.0])
        single = run(base)
        sequenced = run(split)
        self.assertEqual(single.returncode, 0, single.stderr)
        self.assertEqual(sequenced.returncode, 0, sequenced.stderr)
        self.assertEqual(single.stdout, sequenced.stdout)
        diag = parse_fraction_diagnostics(sequenced.stderr)
        self.assertEqual(set(diag), {0.5, 1.0})
        self.assertTrue(all(item["newton"] == 0 for item in diag.values()))
        # Same check with a thermoelastic model and thermal full at each fraction.
        temps = [300.0 + 20.0 * x for x, _ in nodes]
        thermal_base = model_text(nodes, elements, fixes, forces, E, nu, t,
                                  expansion=(1.2e-5, 300.0), temperatures=temps)
        thermal_split = model_text(nodes, elements, fixes, forces, E, nu, t,
                                   expansion=(1.2e-5, 300.0), temperatures=temps,
                                   fractions=[0.5, 1.0])
        a = run(thermal_base)
        b = run(thermal_split)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(b.returncode, 0, b.stderr)
        self.assertEqual(a.stdout, b.stdout)

    def test_plastic_direct_and_threads_agree(self):
        # The bow-tie series model through --direct and CATORY_THREADS=2.
        nodes = [(0.0, 0.0), (0.0, 0.2), (0.5, 0.1),
                 (1.0, 0.0), (1.0, 0.2)]
        elements = [(0, 1, 2), (2, 3, 4)]
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 0): 0.0,
                 (3, 0): 0.2, (4, 0): 0.2}
        text = model_text(nodes, elements, fixes, {}, 1000.0, 0.3, 0.1,
                          plastic=(100.0, 2000.0),
                          plastic_elements={1: (300.0, 2000.0)},
                          fractions=[0.8, 1.0])
        cg = run(text)
        direct = run(text, ("--direct",))
        self.assertEqual(cg.returncode, 0, cg.stderr)
        self.assertEqual(direct.returncode, 0, direct.stderr)
        cg_out, cg_el, _ = parse(cg.stdout)
        d_out, d_el, d_info = parse(direct.stdout)
        self.assertGreater(d_info["iterations"], 0)
        for a, b in zip(cg_out, d_out):
            for x, y in zip(a[2:], b[2:]):
                self.close(x, y, max(abs(x), abs(y), 1.0), 1e-7)
        for a, b in zip(cg_el, d_el):
            for x, y in zip(a, b):
                self.close(x, y, max(abs(x), abs(y), 1.0), 1e-7)
        env = dict(os.environ, CATORY_THREADS="2", CATORY_PARALLEL_MIN="0")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text(text)
            threaded = subprocess.run(
                [str(BINARY), str(path)], capture_output=True, text=True,
                timeout=120, env=env)
        self.assertEqual(threaded.returncode, 0, threaded.stderr)
        self.assertEqual(threaded.stdout, cg.stdout)
        self.assertEqual(threaded.stderr, cg.stderr)



def mazars_branch(kappa, k0, a, b):
    if kappa <= k0:
        return 0.0
    value = 1.0 - (1.0 - a) * k0 / kappa - a * math.exp(-b * (kappa - k0))
    return min(1.0, max(0.0, value))


class MazarsDamage(Base):
    E, NU, T = 1000.0, 0.3, 0.1
    PARAMS = (1e-4, 0.5, 2000.0, 1.34, 2537.0)

    def uniaxial_text(self, fixes, fractions, params=PARAMS):
        nodes, elements = grid(2, 2, 1.0, 0.2)
        return model_text(nodes, elements, fixes, {}, self.E, self.NU, self.T,
                          mazars=params, fractions=fractions), nodes, elements

    def test_roundoff_cannot_support_impossible_loads(self):
        # Both mixed-mode branches are fully broken. The other cases
        # exceed the exponential peak and the K0 plateau respectively.
        cases = [
            (0.2, (1e-4, 1.2, 12000., 1.2, 12000.), -0.003, 1e-18),
            (0., (1e-4, 1., 12000., 1.2, 3000.), 0.0032, 5e-10),
            (0., (1e-21, 0., 0., 0., 0.), -0.001, 1.5e-10),
        ]
        for nu, law, uy, force in cases:
            fixed = {(0, 0): 0., (0, 1): 0., (1, 1): 0., (2, 1): uy}
            if nu:
                fixed[1, 0] = 0.00102
                free = (2, 0)
            else:
                fixed[2, 0] = 0.
                free = (1, 0)
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                              fixed, {free: force}, 30e9, nu, 1., mazars=law)
            for options in ((), ("--direct",)):
                with self.subTest(law=law, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("secant", result.stderr)

    def test_spectral_zero_and_extreme_branch_values(self):
        # Exact rank-one compression, rotated uniaxial tension, unresolved
        # cancellation, and a representable exponential tail respectively.
        h = 1 / 65536
        cases = [
            (0., (1e-21, 1.2, 1e24, 1.2, 1e24), -h, 14*h, -49*h),
            (0.25, (1e-4, 1.2, 12000., 1., 0.), -45*h, 70*h, 195*h),
            (0., (1/1024, 1e18, 1024., 0., 0.), math.nextafter(1/1024, 1.), 0., -0.001),
            (0., (1/1024, 1., 727040., 0., 0.), 1/512, 0., 0.),
        ]
        for i, (nu, law, x, shear, y) in enumerate(cases):
            fixed = {(0, 0): 0., (0, 1): 0., (1, 0): x, (1, 1): 0.,
                     (2, 0): shear, (2, 1): y}
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                              fixed, {}, 30e9, nu, 1., mazars=law)
            for options in ((), ("--direct",)):
                with self.subTest(case=i, options=options):
                    result = run(text, options)
                    if i == 2:
                        self.assertEqual(result.returncode, 1)
                        self.assertIn("cancellation", result.stderr)
                        self.assertEqual(result.stdout, "")
                        continue
                    self.assertEqual(result.returncode, 0, result.stderr)
                    row = parse_mazars_diagnostics(result.stderr)[1]["elements"][1]
                    sx = float(next(line.split()[2] for line in result.stdout.splitlines()
                                    if line.startswith("element ")))
                    if i == 0:
                        self.assertEqual(row["kappa"], 0.)
                        self.assertEqual(sx, 30e9*x)
                    elif i == 1:
                        self.assertEqual(row["alpha_c"], 0.)
                        self.assertEqual(sx, 0.)
                    else:
                        self.assertTrue(math.isclose(sx, 30e9*x*math.exp(-710), rel_tol=1e-12))

    def test_loss_of_support_after_complete_damage(self):
        law = (1e-4, 1.2, 12000., 1.2, 12000.)
        fixed = {(0, 0): 0., (0, 1): 0., (1, 0): 0.001, (1, 1): 0.}
        for options in ((), ("--direct",)):
            for axis, fractions in [(1, [1.]), (0, [0.05, 1., 0.05, 0., 0.1])]:
                text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                                  {**fixed, (2, axis): 0.}, {}, 30e9, 0.2, 1.,
                                  mazars=law, fractions=fractions)
                result = run(text, options)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("secant support check", result.stderr)

            # The upper triangle breaks in vertical tension. Every free
            # node still belongs to the lower triangle, but it can rotate
            # about node 1 unless node 2 is held vertically.
            supports = {(0, 0): 0., (0, 1): 0., (1, 0): 0.,
                        (2, 0): 0., (2, 1): 0.001}
            for stable in (False, True):
                if stable:
                    supports[1, 1] = 0.
                text = model_text([(0, 0), (1, 0), (0, 1), (1, -1)],
                                  [(0, 1, 2), (1, 0, 3)], supports, {},
                                  30e9, 0., 1., mazars=law)
                result = run(text, options)
                if stable:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("mechanism", result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_uniaxial_failure_independent_of_stress_scale(self):
        nu = 0.1875
        x = 0.00115966796875
        for young in (30e9, 32e9):
            for options in ((), ("--direct",)):
                # Exact lateral contraction leaves no compression branch
                # to restrain the last free displacement after tensile failure.
                for lateral in (-nu*x, -nu*x - 1e-14):
                    fixed = {(0, 0): 0., (0, 1): 0., (1, 0): x,
                             (1, 1): 0., (2, 1): lateral}
                    text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                                      fixed, {}, young, nu, 1.,
                                      mazars=(1e-4, 1.2, 12000., 1.34, 2537.))
                    result = run(text, options)
                    if lateral == -nu*x:
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertIn("secant support check", result.stderr)
                        self.assertEqual(result.stdout, "")
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        row = parse_mazars_diagnostics(result.stderr)[1]["elements"][1]
                        expected = -nu*(lateral + nu*x) / ((1-nu**2)*x)
                        self.assertTrue(math.isclose(row["alpha_c"], expected, rel_tol=1e-12))

    def test_failure_after_dividing_by_element_size(self):
        for options in ((), ("--direct",)):
            for change in (0., 3e-14, -3e-14):
                fixed = {(0, 0): 0., (0, 1): 0., (1, 0): 1/256,
                         (1, 1): 0., (2, 1): -0.1875/256 + change}
                text = model_text([(0, 0), (3, 0), (0, 3)], [(0, 1, 2)],
                                  fixed, {}, 30e9, 0.1875, 1.,
                                  mazars=(1e-4, 1.2, 12000., 1.34, 2537.))
                result = run(text, options)
                if change < 0:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    row = parse_mazars_diagnostics(result.stderr)[1]["elements"][1]
                    self.assertGreater(row["alpha_c"], 1e-12)
                else:
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("support check", result.stderr)

    def test_rank_one_compression_before_length_scaling(self):
        # The strain numerator is -h * (1, -7) outer (1, -7). Dividing
        # its components by three first can manufacture positive strain.
        h = 2**-16
        law = (1e-21, 1.2, 1e24, 1.2, 1e24)
        for options in ((), ("--direct",)):
            for length in (1, 3, 5, 7):
                nodes = [(0, 0), (length, 0), (0, length)]
                fixed = {(0, 0): 0., (0, 1): 0., (1, 0): -h,
                         (1, 1): 0., (2, 0): 14*h, (2, 1): -49*h}
                text = model_text(nodes, [(0, 1, 2)], fixed, {}, 30e9, 0., 1., mazars=law)
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                row = parse_mazars_diagnostics(result.stderr)[1]["elements"][1]
                self.assertEqual((row["kappa"], row["damage"]), (0., 0.))
                rx = float(next(line.split()[6] for line in result.stdout.splitlines()
                                if line.startswith("node 2 ")))
                self.assertAlmostEqual(rx, -30e9*h/2, delta=1e-8)

            nodes = [(0, 0), (3, 0), (0, 3), (6, 0), (3, 3), (3, -3), (6, -3)]
            del fixed[1, 0]
            for i, (x, y) in enumerate([(-2*h, 0.), (-h, .001), (-h, 0.), (-h, 0.)], 3):
                fixed[i, 0], fixed[i, 1] = x, y
            text = model_text(nodes, [(0, 1, 2), (1, 3, 4), (1, 5, 6)],
                              fixed, {}, 30e9, 0., 1., mazars=law)
            result = run(text, options)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn("secant support check", result.stderr)

    def test_slender_uniaxial_failure_independent_of_vertex_order(self):
        # Rotation and axial extension on a thin right triangle. The
        # vertical strain involves subtracting nearly equal products
        # for some choices of origin. No free shear support remains.
        nodes = [(0., 0.), (1.0009765625, 0.), (1.0009765625, 0.004638671875)]
        fixed = {(0, 0): 0., (0, 1): 0., (1, 0): 0.0014051795008074297,
                 (1, 1): 0.006842613220214844, (2, 1): 0.006841392256319325}
        for order in itertools.permutations(range(3)):
            text = model_text(nodes, [order], fixed, {}, 30e9, 0.1875, 1.,
                              mazars=(1e-4, 1.2, 12000., 1.34, 2537.))
            for options in ((), ("--direct",)):
                with self.subTest(order=order, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertRegex(result.stderr, "stress sign|support check")

    def test_unresolved_threshold_does_not_commit_damage(self):
        # The exact strain is 11/1024 divided by 11. One ulp above
        # threshold would destroy this material for the steep branch.
        k0 = 1/1024
        law = (k0, 1.2, 1e24, 1.2, 1e24)
        for options in ((), ("--direct",)):
            for width in (8, 11, 13):
                nodes = [(0, 0), (width, 0), (0, 12)]
                fixed = {(0, 0): 0., (0, 1): 0., (1, 0): width*k0,
                         (1, 1): 0., (2, 0): 0., (2, 1): 0.}
                for params in (law, (k0, 1.2, 12000., 1.2, 12000.)):
                    text = model_text(nodes, [(0, 1, 2)], fixed, {}, 30e9, 0., 1.,
                                      mazars=params, fractions=[1., 0., 0.5])
                    result = run(text, options)
                    if params == law:
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertEqual(result.stdout, "")
                        self.assertIn("strain rounding interval", result.stderr)
                        self.assertNotIn("accepted_residual_norm", result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        last = parse_mazars_diagnostics(result.stderr)[3]
                        self.assertAlmostEqual(last["sum_rx_N"], 87890625., delta=1e-5)
                        self.assertLess(last["elements"][1]["damage"], 1e-12)

            nodes = [(0, 0), (11, 0), (0, 12), (22, 0), (22, 12), (11, -11), (22, -11)]
            fixed = {(1, 1): 0.}
            for i, x, y in [(0, -11, 0), (2, -11, 0), (3, 11, 0),
                            (4, 11, 24), (5, 0, 0), (6, 0, 0)]:
                fixed[i, 0], fixed[i, 1] = x*k0, y*k0
            text = model_text(nodes, [(0, 1, 2), (3, 1, 4), (1, 5, 6)],
                              fixed, {}, 30e9, 0., 1., mazars=law)
            result = run(text, options)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("strain rounding interval", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_tiny_extension_beside_rotation_is_not_lost(self):
        # Referencing vertex 3 rounds the horizontal jump to vertex 2
        # to exactly 2**-9 unless the subtraction residual is retained.
        nodes = [(0., 0.), (1., 0.), (0., 1.)]
        fixed = {(0, 0): 0., (0, 1): 0., (1, 0): 2**-64,
                 (1, 1): 2**-9, (2, 0): -2**-9}
        for order, options, loaded in itertools.product(
                itertools.permutations(range(3)), ((), ("--direct",)), (False, True)):
            with self.subTest(order=order, options=options, loaded=loaded):
                supports = fixed.copy()
                forces = {}
                if loaded:
                    forces[2, 1] = -30e9 / 2048
                else:
                    supports[2, 1] = -2**-10
                text = model_text(nodes, [order], supports, forces, 30e9, 0., 1.,
                                  mazars=(1e-21, 1.2, 1e24, 1.2, 1e24),
                                  fractions=[1., 0., 0.5])
                result = run(text, options)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("unresolved positive strain", result.stderr)
                self.assertNotIn("accepted_residual_norm", result.stderr)

    def test_spectral_sign_is_independent_of_length_units(self):
        # det(eps) = -2**-80, so the positive principal strain exceeds
        # K0 even though the direct difference of mean and radius is zero.
        base, delta = 2**-10, 2**-40
        for exponent, options, loaded in itertools.product(
                (-700, -460, 0, 460, 700), ((), ("--direct",)), (False, True)):
            length = math.ldexp(1., exponent)
            nodes = [(0., 0.), (length, 0.), (0., length)]
            fixed = {(0, 0): 0., (0, 1): 0., (1, 0): -(base+delta)*length,
                     (1, 1): base*length, (2, 0): base*length}
            forces = {}
            if loaded:
                forces[2, 1] = -15e9*(base-delta)
            else:
                fixed[2, 1] = -(base-delta)*length
            text = model_text(nodes, [(0, 1, 2)], fixed, forces, 30e9, 0., 1/length,
                              mazars=(1e-25, 1.2, 1e28, 1.2, 1e28),
                              fractions=[1., 0., 0.5])
            with self.subTest(exponent=exponent, options=options, loaded=loaded):
                result = run(text, options)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("unresolved positive strain", result.stderr)
                self.assertNotIn("accepted_residual_norm", result.stderr)

    def test_shear_cycle_across_length_scales(self):
        # The positive principal strain is 0.0002. Its tensile weight
        # under pure shear is 1/(1+nu). The peak survives unloading.
        nu = 0.2
        law = (1e-4, 0.8, 12000., 1.2, 3000.)
        dt = mazars_branch(0.0002, law[0], *law[1:3])
        dc = mazars_branch(0.0002, law[0], *law[3:])
        expected = 30e9 * 0.0001 / (1+nu) * (1-(dt+nu*dc)/(1+nu))
        for exponent in (-700, -512, -460, -256, -128, -64, 0, 64, 128, 256, 460, 512, 700):
            length = math.ldexp(1., exponent)
            fixed = {(0, 0): 0., (0, 1): 0., (1, 0): 0., (1, 1): length*0.0002,
                     (2, 0): length*0.0002, (2, 1): 0.}
            text = model_text([(0., 0.), (length, 0.), (0., length)], [(0, 1, 2)],
                              fixed, {}, 30e9, nu, 1/length, mazars=law, fractions=[1., 0., 0.5])
            for options in ((), ("--direct",)):
                with self.subTest(exponent=exponent, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    tau = float(next(line.split()[4] for line in result.stdout.splitlines()
                                     if line.startswith("element ")))
                    self.assertAlmostEqual(tau, expected, delta=1e-7)
                    row = parse_mazars_diagnostics(result.stderr)[3]["elements"][1]
                    self.assertAlmostEqual(row["kappa"], 0.0002, delta=1e-16)

    def test_tiny_tensile_stiffness_survives_unloading(self):
        # The retained fraction is positive even though printed damage
        # rounds to one. Exact lateral contraction excludes compression.
        nu, ux, young, thickness = 0.1875, 1/256, 30e9, 1e15
        nodes = [(0., 0.), (3., 0.), (0., 3.)]
        fixed = {(0, 0): 0., (0, 1): 0., (1, 0): ux,
                 (1, 1): 0., (2, 1): -nu*ux}
        fractions = (1., 0.5, 0., 0.5)
        retained = math.exp(-60000*(ux/3 - 1e-4))
        peak = thickness * young * ux * retained / 2
        for compression in ((1.34, 2537.), (1., 60000.)):
            text = model_text(nodes, [(0, 1, 2)], fixed, {}, young, nu, thickness,
                              mazars=(1e-4, 1., 60000., *compression), fractions=fractions)
            for options in ((), ("--direct",)):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                history = parse_mazars_diagnostics(result.stderr)
                for step, f in enumerate(fractions, 1):
                    row = history[step]
                    self.assertEqual(row["elements"][1]["alpha_c"], 0.)
                    self.assertTrue(math.isclose(row["sum_rx_N"], f*peak, rel_tol=1e-12))

    def test_uncertain_weight_cannot_dominate_positive_stiffness(self):
        nodes = [(0., 0.), (1.0009765625, 0.), (1.0009765625, 0.004638671875)]
        fixed = {(0, 0): 0., (0, 1): 0., (1, 0): 0.0014051795008074297,
                 (1, 1): 0.006842613220214844, (2, 1): 0.006841392256319325}
        text = model_text(nodes, [(0, 1, 2)], fixed, {}, 30e9, 0.1875, 1.,
                          mazars=(1e-4, 1., 60000., 1.34, 2537.))
        for options in ((), ("--direct",)):
            result = run(text, options)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn("stress sign", result.stderr)

    def test_shear_induced_compression_near_tensile_failure(self):
        # The free y component gives zero transverse stress. With shear,
        # the in-plane stress determinant is negative. The smaller stress
        # is quadratic in shear and can disappear in the strain split.
        x, nu = 2**-10, 0.1875
        for options, gamma, equal in itertools.product(
                ((), ("--direct",)), (0., 2**-38, -2**-38), (False, True)):
            fixed = {(0, 0): 0., (0, 1): 0., (1, 0): x,
                     (1, 1): gamma, (2, 0): 0.}
            compression = (1., 90000.) if equal else (1.34, 2537.)
            fractions = (1., 0.5, 0., 0.5)
            text = model_text([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)],
                              fixed, {}, 30e9, nu, 1e15, fractions=fractions,
                              mazars=(1e-4, 1., 90000., *compression))
            with self.subTest(options=options, gamma=gamma, equal=equal):
                result = run(text, options)
                if gamma and not equal:
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("stress sign", result.stderr)
                    self.assertNotIn("accepted_residual_norm", result.stderr)
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                history = parse_mazars_diagnostics(result.stderr)
                peak = 15e9 * 1e15 * x * math.exp(-90000*(x - 1e-4))
                for step, f in enumerate(fractions, 1):
                    self.assertTrue(math.isclose(history[step]["sum_rx_N"], f*peak,
                                                 rel_tol=1e-12))
                    ac = history[step]["elements"][1]["alpha_c"]
                    if gamma and f:
                        # Leading term, relative correction O((gamma/x)^2).
                        expected = nu * (gamma / (2*(1+nu)*x))**2
                        self.assertTrue(math.isclose(ac, expected, rel_tol=1e-12))
                    else:
                        self.assertEqual(ac, 0.)

    def test_rotated_tension_cannot_hide_a_compressive_branch(self):
        # At 45 degrees pure tension gives 38*x == 13*gamma. The
        # perturbation may be lost in either the gradient sum or the
        # conversion to stress, even though its effect dominates the load.
        x, gamma = 13/32768, 38/32768
        cases = [(x, gamma, 0.), (x, gamma, 2**-64), (x, gamma, 2**-62),
                 (0.0003967285156250002, 0.0011596679687500007, 0.)]
        for normal, shear, perturbation in cases:
            excess = 13*(Fraction(shear)+Fraction(perturbation)) - 38*Fraction(normal)
            self.assertGreaterEqual(excess, 0)
            fixed = {(0, 0): 0., (0, 1): 0., (1, 0): normal, (1, 1): shear,
                     (2, 0): perturbation, (2, 1): normal}
            fractions = (1., 0.5, 0., 0.5)
            text = model_text([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)],
                              fixed, {}, 30e9, 0.1875, 1e15, fractions=fractions,
                              mazars=(1e-4, 1., 90000., 1.34, 2537.))
            for options in ((), ("--direct",)):
                with self.subTest(options=options, excess=excess):
                    result = run(text, options)
                    if excess:
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertEqual(result.stdout, "")
                        self.assertIn("stress sign", result.stderr)
                        self.assertNotIn("accepted_residual_norm", result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        history = parse_mazars_diagnostics(result.stderr)
                        peak = 7.5e24 / 1024 * math.exp(-90000*(1/1024 - 1e-4))
                        for step, f in enumerate(fractions, 1):
                            self.assertTrue(math.isclose(history[step]["sum_rx_N"], f*peak,
                                                         rel_tol=1e-12))

    def test_fraction_rounding_cannot_certify_rotated_tension(self):
        scale = 61 / 64
        normal = 0.00041623975409836063
        shear = 0.0012167008196721312
        # The exact input has a negative minor principal stress, but
        # rounded prescribed displacements appear exactly uniaxial.
        self.assertGreater(13*Fraction(shear), 38*Fraction(normal))
        self.assertEqual(13*Fraction(shear*scale), 38*Fraction(normal*scale))
        for options in ((), ("--direct",)):
            for fractions in ((1.,), (scale,), (scale, 0., scale/2)):
                fixed = {(0, 0): 0., (0, 1): 0., (1, 0): normal, (1, 1): shear,
                         (2, 0): 0., (2, 1): normal}
                text = model_text([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)],
                                  fixed, {}, 30e9, 0.1875, 1e15, fractions=fractions,
                                  mazars=(1e-4, 1., 90000., 1.34, 2537.))
                with self.subTest(options=options, fractions=fractions):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("stress sign", result.stderr)
                    self.assertNotIn("accepted_residual_norm", result.stderr)

    def test_fractional_rigid_translation_preserves_reactions_and_history(self):
        # The axial extension is one ulp of the translation. Rounding
        # each scaled boundary value before subtraction changes it by 1/3.
        params = (1e-4, 0.8, 12000., 1.34, 2537.)
        for power, options in itertools.product((30, 40), ((), ("--direct",))):
            extension = math.ulp(2.**power)
            peak = 0.75 * extension
            damage = mazars_branch(peak, *params[:3])
            for shift, fractions in itertools.product(
                    (0., 2.**power), ((0.75,), (0.75, 0., 0.5))):
                fixed = {(0, 0): shift, (0, 1): 0., (1, 0): shift + extension,
                         (1, 1): 0., (2, 0): shift}
                text = model_text([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)],
                                  fixed, {}, 30e9, 0.25, 1., mazars=params,
                                  fractions=fractions)
                with self.subTest(power=power, options=options, shift=shift, path=fractions):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows = parse_mazars_diagnostics(result.stderr)
                    for step, f in enumerate(fractions, 1):
                        row = rows[step]["elements"][1]
                        self.assertAlmostEqual(row["kappa"], peak, delta=1e-16)
                        self.assertAlmostEqual(row["eps_eq"], f*extension, delta=1e-16)
                        self.assertAlmostEqual(row["damage"], damage if f else 0., delta=1e-12)
                    nodes = {int(v[1]): list(map(float, v[4:])) for v in
                             (line.split() for line in result.stdout.splitlines())
                             if v and v[0] == "node"}
                    axial = fractions[-1] * extension
                    self.assertAlmostEqual(nodes[2][2], 15e9*axial*(1-damage), delta=1e-6)
                    self.assertAlmostEqual(nodes[3][1], -0.25*axial, delta=1e-16)
                    self.assertAlmostEqual(nodes[3][3], 0., delta=1e-6)

    def test_rotated_affine_cycles(self):
        # Prescribe a constant strain on the perimeter with a free centre.
        # Start from principal effective stresses divided by E, so the oracle
        # needs neither an eigensolver nor the solver's stress decomposition.
        nodes = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)]
        cells = [(i, (i + 1) % 4, 4) for i in range(4)]
        fractions = (0.25, 0.5, 1., 1., 0.25, 0., 0.75)
        E, nu, k0 = 30e9, 0.2, 1e-4
        params = (k0, 0.8, 12000., 1.2, 3000.)
        for major, minor in [(2, 0), (0, -9), (2, -2), (2, 2),
                             (-5, -5), (1, -8), (1, 0)]:
            a, b = major * k0, minor * k0
            x, y, z = a - nu*b, b - nu*a, -nu*(a + b)
            eq = math.hypot(max(0, x), max(0, y), max(0, z))
            if b >= 0:
                weight = 1.
            elif a <= 0:
                weight = 0.
            else:
                # The tensile stress contributes a along the first axis
                # and -nu*a out of plane. The second strain is negative.
                weight = a * (x - nu*max(z, 0)) / eq**2
            for theta in (0., 0.27, math.pi/4, 1.39, math.pi/2):
                c, s = math.cos(theta), math.sin(theta)
                ex, ey, shear = c*c*x + s*s*y, s*s*x + c*c*y, c*s*(x-y)
                fixes = {}
                for i, (u, v) in enumerate(nodes[:4]):
                    fixes[i, 0] = ex*u + shear*v
                    fixes[i, 1] = ey*v + shear*u
                text = model_text(nodes, cells, fixes, {}, E, nu, 0.1,
                                  fractions=fractions, mazars=params)
                for options in ((), ("--direct",)):
                    with self.subTest(a=a, b=b, theta=theta, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        history = parse_mazars_diagnostics(result.stderr)
                        peak = 0.
                        for step, f in enumerate(fractions, 1):
                            peak = max(peak, f*eq)
                            dt = mazars_branch(peak, k0, *params[1:3])
                            dc = mazars_branch(peak, k0, *params[3:])
                            damage = weight*dt + (1-weight)*dc if f else 0.
                            fields = history[step]["elements"]
                            self.assertEqual(len(fields), 4)
                            for row in fields.values():
                                self.assertAlmostEqual(row["kappa"], peak, delta=1e-14)
                                self.assertAlmostEqual(row["eps_eq"], f*eq, delta=1e-14)
                                self.assertAlmostEqual(row["damage"], damage, delta=1e-11)
                        scale = E * fractions[-1] * (1-damage)
                        expected = (c*c*a+s*s*b, s*s*a+c*c*b, c*s*(a-b))
                        stresses = [line.split()[2:5] for line in result.stdout.splitlines()
                                    if line.startswith("element ")]
                        self.assertEqual(len(stresses), 4)
                        for stress in stresses:
                            for value, ref in zip(stress, expected):
                                self.assertAlmostEqual(float(value), scale*ref, delta=1e-5)

    def test_tension_cycle_analytic_history_and_unloading(self):
        E, nu, t, W, H = self.E, self.NU, self.T, 1.0, 0.2
        k0, at, bt, ac, bc = self.PARAMS
        emax = 3e-4
        fractions = [Fraction("0.5"), Fraction("1.0"), Fraction("0.35"),
                     Fraction("0.0"), Fraction("0.8")]
        fixes = {}
        for j in range(3):
            fixes[(j * 3, 0)] = 0.0
            fixes[(j * 3 + 2, 0)] = emax
        fixes[(0, 1)] = 0.0
        peak = 0.0
        for index, fraction in enumerate(fractions):
            prefix = [float(v) for v in fractions[:index + 1]]
            strain = float(fraction) * emax
            peak = max(peak, strain)
            damage_peak = mazars_branch(peak, k0, at, bt)
            stress = (1.0 - damage_peak) * E * strain
            text, nodes, _ = self.uniaxial_text(fixes, prefix)
            result = run(text)
            self.assertEqual(result.returncode, 0, result.stderr)
            out, elements_out, info = parse(result.stdout)
            diag = parse_mazars_diagnostics(result.stderr)
            step = index + 1
            self.assertIn(step, diag)
            self.assertEqual(diag[step]["fraction"], prefix[-1])
            self.assertLessEqual(diag[step]["accepted"], 1e-8)
            self.assertLessEqual(info["residual"], 1e-8)
            for e in range(1, 9):
                history = diag[step]["elements"][e]
                self.close(history["kappa"], peak, max(peak, 1e-12), 1e-8)
                self.close(history["eps_eq"], strain, max(strain, 1e-12), 1e-8)
                self.close(history["d_t"], damage_peak, max(damage_peak, 1e-12), 1e-8)
                self.close(history["d_c"], mazars_branch(peak, k0, ac, bc),
                           max(mazars_branch(peak, k0, ac, bc), 1e-12), 1e-8)
                if strain > 0.0:
                    self.close(history["alpha_t"], 1.0, 1.0, 1e-8)
                    self.assertLessEqual(history["alpha_c"], 1e-8)
                    self.close(history["damage"], damage_peak,
                               max(damage_peak, 1e-12), 1e-8)
                else:
                    self.assertEqual(history["damage"], 0.0)
                    self.assertEqual(history["alpha_t"], 0.0)
                    self.assertEqual(history["alpha_c"], 0.0)
            scale = max(abs(stress), 1e-12)
            for row in elements_out:
                self.close(row[0], stress, scale)
                self.close(row[1], 0.0, scale)
                self.close(row[2], 0.0, scale)
                self.close(row[3], abs(stress), scale)
            for (x, y), row in zip(nodes, out):
                self.close(row[2], strain * x, max(abs(strain) * W, 1e-14), 1e-7)
                self.close(row[3], -nu * strain * y, max(abs(strain) * W, 1e-14), 1e-7)
            expected_force = stress * t * H
            self.close(diag[step]["sum_rx_N"], expected_force,
                       max(abs(expected_force), 1e-12), 1e-7)
            self.close(diag[step]["sum_fy_N"], 0.0, max(abs(expected_force), 1e-12), 1e-7)
            for value in info["equilibrium"]:
                self.assertLessEqual(abs(value), 1e-7 * max(abs(expected_force), 1e-6))

    def test_compression_analytic_ac_above_one_ezz_and_both_solvers(self):
        E, nu, t, W, H = self.E, self.NU, self.T, 1.0, 0.2
        k0, at, bt, ac, bc = self.PARAMS
        self.assertGreater(ac, 1.0)
        axial = 7e-4
        eps_eq = math.sqrt(2.0) * nu * axial
        damage_c = mazars_branch(eps_eq, k0, ac, bc)
        damage_t = mazars_branch(eps_eq, k0, at, bt)
        stress = -(1.0 - damage_c) * E * axial
        fixes = {}
        for j in range(3):
            fixes[(j * 3, 0)] = 0.0
            fixes[(j * 3 + 2, 0)] = -axial
        fixes[(0, 1)] = 0.0
        text, nodes, _ = self.uniaxial_text(fixes, [0.5, 1.0])
        runs = {}
        for options in ((), ("--direct",)):
            result = run(text, options)
            self.assertEqual(result.returncode, 0, result.stderr)
            out, elements_out, info = parse(result.stdout)
            diag = parse_mazars_diagnostics(result.stderr)
            self.assertIn(2, diag)
            self.assertEqual(diag[2]["fraction"], 1.0)
            self.assertLessEqual(diag[2]["accepted"], 1e-8)
            self.assertLessEqual(info["residual"], 1e-8)
            for e in range(1, 9):
                history = diag[2]["elements"][e]
                self.close(history["kappa"], eps_eq, eps_eq, 1e-8)
                self.close(history["eps_eq"], eps_eq, eps_eq, 1e-8)
                # ezz from plane stress doubles the positive strain norm
                # under uniaxial compression; omitting it would give
                # eps_eq = nu * axial instead of sqrt(2) * nu * axial.
                self.assertGreater(history["eps_eq"], 1.2 * nu * axial)
                self.assertLessEqual(history["alpha_t"], 1e-9)
                self.close(history["alpha_c"], 1.0, 1.0, 1e-9)
                self.close(history["d_c"], damage_c, damage_c, 1e-8)
                self.close(history["d_t"], damage_t, damage_t, 1e-8)
                self.close(history["damage"], damage_c, damage_c, 1e-8)
                self.assertGreater(history["damage"], 0.0)
                self.assertLess(history["damage"], 1.0)
            for row in elements_out:
                self.close(row[0], stress, abs(stress))
                self.close(row[1], 0.0, abs(stress))
                self.close(row[2], 0.0, abs(stress))
                self.close(row[3], abs(stress), abs(stress))
            for (x, y), row in zip(nodes, out):
                self.close(row[2], -axial * x, axial * W, 1e-7)
                self.close(row[3], nu * axial * y, axial * H, 1e-7)
            expected_force = stress * t * H
            self.close(diag[2]["sum_rx_N"], expected_force, abs(expected_force), 1e-7)
            for value in info["equilibrium"]:
                self.assertLessEqual(abs(value), 1e-7 * max(abs(expected_force), 1e-6))
            runs[options] = (out, elements_out, info)
            if options == ("--direct",):
                solver = [line for line in result.stdout.splitlines()
                          if line.startswith("# solver ")]
                self.assertEqual(len(solver), 1)
                fields = solver[0].split()
                self.assertEqual(fields[2:4], ["ldlt", "rcm"])
                self.assertGreater(int(fields[9]), 0)
        cg_out, cg_el, _ = runs[()]
        d_out, d_el, _ = runs[("--direct",)]
        for a, b in zip(cg_out, d_out):
            for x, y in zip(a, b):
                self.close(x, y, max(abs(x), abs(y), 1e-6), 1e-7)
        for a, b in zip(cg_el, d_el):
            for x, y in zip(a, b):
                self.close(x, y, max(abs(x), abs(y), 1e-6), 1e-7)

    def test_shear_analytic_weights_beta_one_and_both_solvers(self):
        E, nu, t = self.E, self.NU, self.T
        W, H, gamma = 1.0, 0.4, 4e-4
        params = (1e-4, 0.8, 800.0, 1.34, 2537.0)
        k0, at, bt, ac, bc = params
        eps_eq = gamma / 2.0
        dt = mazars_branch(eps_eq, k0, at, bt)
        dc = mazars_branch(eps_eq, k0, ac, bc)
        alpha_t = 1.0 / (1.0 + nu)
        alpha_c = nu / (1.0 + nu)
        damage = alpha_t * dt + alpha_c * dc
        shear_modulus = E / (2.0 * (1.0 + nu))
        stress_xy = (1.0 - damage) * shear_modulus * gamma
        nodes, elements = grid(2, 2, W, H)
        fixes = {}
        for index, (x, y) in enumerate(nodes):
            if index == 4:  # centre node remains free
                continue
            fixes[(index, 0)] = gamma * y
            fixes[(index, 1)] = 0.0
        text = model_text(nodes, elements, fixes, {}, E, nu, t,
                          mazars=params, fractions=[0.5, 1.0])
        runs = {}
        for options in ((), ("--direct",)):
            result = run(text, options)
            self.assertEqual(result.returncode, 0, result.stderr)
            out, elements_out, info = parse(result.stdout)
            diag = parse_mazars_diagnostics(result.stderr)
            self.assertEqual(set(diag), {1, 2})
            self.assertLessEqual(diag[2]["accepted"], 1e-8)
            self.assertLessEqual(info["residual"], 1e-8)
            for e in range(1, 9):
                history = diag[2]["elements"][e]
                self.close(history["kappa"], eps_eq, eps_eq, 1e-8)
                self.close(history["eps_eq"], eps_eq, eps_eq, 1e-8)
                self.close(history["alpha_t"], alpha_t, 1.0, 1e-8)
                self.close(history["alpha_c"], alpha_c, 1.0, 1e-8)
                self.close(history["d_t"], dt, dt, 1e-8)
                self.close(history["d_c"], dc, dc, 1e-8)
                self.close(history["damage"], damage, damage, 1e-8)
            for row in elements_out:
                self.close(row[0], 0.0, abs(stress_xy))
                self.close(row[1], 0.0, abs(stress_xy))
                self.close(row[2], stress_xy, abs(stress_xy))
                self.close(row[3], math.sqrt(3.0) * abs(stress_xy),
                           abs(stress_xy))
            for (x, y), row in zip(nodes, out):
                self.close(row[2], gamma * y, gamma * H, 1e-7)
                self.close(row[3], 0.0, gamma * H, 1e-7)
            for value in info["equilibrium"]:
                self.assertLessEqual(abs(value), 1e-7 * max(abs(stress_xy), 1e-6))
            runs[options] = (out, elements_out)
        cg_out, cg_el = runs[()]
        d_out, d_el = runs[("--direct",)]
        for a, b in zip(cg_out, d_out):
            for x, y in zip(a, b):
                self.close(x, y, max(abs(x), abs(y), 1e-6), 1e-7)
        for a, b in zip(cg_el, d_el):
            for x, y in zip(a, b):
                self.close(x, y, max(abs(x), abs(y), 1e-6), 1e-7)

    def test_force_fraction_pre_peak(self):
        E, nu, t, W, H = self.E, self.NU, self.T, 1.0, 0.2
        k0, at, bt, ac, bc = self.PARAMS
        target_stress = 0.12
        nodes, elements = grid(2, 2, W, H)
        fixes = {}
        for j in range(3):
            fixes[(j * 3, 0)] = 0.0
        fixes[(0, 1)] = 0.0
        total_force = target_stress * t * H
        segment = total_force / 2.0
        forces = {}
        for j in range(3):
            node = j * 3 + 2
            forces[(node, 0)] = segment * (0.5 if j in (0, 2) else 1.0)
        text = model_text(nodes, elements, fixes, forces, E, nu, t,
                          mazars=self.PARAMS, fractions=[0.5, 1.0])

        def stress_at(strain):
            damage = mazars_branch(strain, k0, at, bt)
            return (1.0 - damage) * E * strain

        lo, hi = 0.0, 2e-4
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if stress_at(mid) < target_stress:
                lo = mid
            else:
                hi = mid
        strain = 0.5 * (lo + hi)
        damage = mazars_branch(strain, k0, at, bt)
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, elements_out, info = parse(result.stdout)
        diag = parse_mazars_diagnostics(result.stderr)
        self.assertLessEqual(diag[2]["accepted"], 1e-8)
        for row in elements_out:
            self.close(row[0], target_stress, target_stress, 1e-7)
        for e in range(1, 9):
            history = diag[2]["elements"][e]
            self.close(history["kappa"], strain, max(strain, 1e-12), 1e-7)
            self.close(history["damage"], damage, max(damage, 1e-12), 1e-7)
        for (x, y), row in zip(nodes, out):
            self.close(row[2], strain * x, abs(strain) * W, 1e-7)
            self.close(row[3], -nu * strain * y, abs(strain) * W, 1e-7)
        expected_force = target_stress * t * H
        # The load is applied on free dofs, so no driven prescribed support
        # carries it and the reported prescribed-support resultant is zero.
        self.assertEqual(diag[2]["sum_rx_N"], 0.0)
        for value in info["equilibrium"]:
            self.assertLessEqual(abs(value), 1e-7 * max(expected_force, 1e-6))

    def test_partially_free_nonhomogeneous_history_and_equilibrium(self):
        E, nu, t, W, H = self.E, self.NU, self.T, 2.0, 1.0
        params = (1e-4, 0.5, 1000.0, 1.34, 2537.0)
        nodes, elements = grid(4, 2, W, H)
        fixes = {}
        for j in range(3):
            left = j * 5
            fixes[(left, 0)] = 0.0
            fixes[(left, 1)] = 0.0
            fixes[(j * 5 + 4, 1)] = -0.002
        text = model_text(nodes, elements, fixes, {}, E, nu, t,
                          mazars=params, fractions=[0.5, 1.0])
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, elements_out, info = parse(result.stdout)
        diag = parse_mazars_diagnostics(result.stderr)
        self.assertEqual(set(diag), {1, 2})
        self.assertLessEqual(diag[2]["accepted"], 1e-8)
        self.assertLessEqual(info["residual"], 1e-8)
        self.assertGreater(info["iterations"], 0)
        damages = []
        for e in range(1, 17):
            first = diag[1]["elements"][e]
            second = diag[2]["elements"][e]
            self.assertGreaterEqual(second["kappa"], first["kappa"] - 1e-12)
            self.assertGreaterEqual(second["damage"], 0.0)
            self.assertLessEqual(second["damage"], 1.0)
            damages.append(second["damage"])
        self.assertTrue(any(value == 0.0 for value in damages))
        self.assertTrue(any(value > 0.1 for value in damages))
        for j in range(3):
            self.assertEqual(out[j * 5][2], 0.0)
            self.assertEqual(out[j * 5][3], 0.0)
            self.close(out[j * 5 + 4][3], -0.002, 0.002, 1e-8)
        internal = [[0.0, 0.0] for _ in nodes]
        peak = 0.0
        for tri, stress in zip(elements, elements_out):
            peak = max(peak, *(abs(v) for v in stress[:3]))
            (x1, y1), (x2, y2), (x3, y3) = (nodes[i] for i in tri)
            det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
            area = abs(det) / 2.0
            grad = [((y2 - y3) / det, (x3 - x2) / det),
                    ((y3 - y1) / det, (x1 - x3) / det),
                    ((y1 - y2) / det, (x2 - x1) / det)]
            sxx, syy, sxy = stress[:3]
            for (gx, gy), node in zip(grad, tri):
                internal[node][0] += t * area * (gx * sxx + gy * sxy)
                internal[node][1] += t * area * (gy * syy + gx * sxy)
        scale = peak * t * max(W, H)
        for n in range(len(nodes)):
            for axis in (0, 1):
                if (n, axis) not in fixes:
                    self.assertLessEqual(abs(internal[n][axis]), 1e-7 * scale)
        total_rx = sum(row[4] for row in out)
        total_ry = sum(row[5] for row in out)
        self.assertLessEqual(abs(total_rx), 1e-7 * scale)
        self.assertLessEqual(abs(total_ry), 1e-7 * scale)
        driven_fy = sum(out[j * 5 + 4][5] for j in range(3))
        self.close(diag[2]["sum_fy_N"], driven_fy, max(abs(driven_fy), 1e-12), 1e-7)
        for value in info["equilibrium"]:
            self.assertLessEqual(abs(value), 1e-7 * scale * max(W, H))

    def test_mazars_statement_rejections(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        elements = [(0, 1, 2)]
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
        base = model_text(nodes, elements, fixes, {(1, 0): 1e-5},
                          1000.0, 0.3, 0.1)
        good = base + "mazars 1e-4 0.5 2000 1.34 2537\nfractions 0.5 1\n"
        self.assertEqual(run(good).returncode, 0)
        bad = [
            (base + "mazars 1e-4 0.5 2000 1.34 2537\n"
                   "mazars 1e-4 0.5 2000 1.34 2537\n", "given twice"),
            (base + "mazars 0 0.5 2000 1.34 2537\n",
             "K0 must be greater than zero"),
            (base + "mazars -1e-4 0.5 2000 1.34 2537\n",
             "K0 must be greater than zero"),
            (base + "mazars 1e-4 -0.1 2000 1.34 2537\n",
             "AT must be non-negative"),
            (base + "mazars 1e-4 0.5 -1 1.34 2537\n",
             "BT must be non-negative"),
            (base + "mazars 1e-4 0.5 2000 -1 2537\n",
             "AC must be non-negative"),
            (base + "mazars 1e-4 0.5 2000 1.34 -1\n",
             "BC must be non-negative"),
            (base + "mazars nan 0.5 2000 1.34 2537\n", "not finite"),
            (base + "mazars 1e-4 inf 2000 1.34 2537\n", "not finite"),
            (base + "mazars 1e-4 0.5 2000 1.34\n",
             "expected: mazars K0 AT BT AC BC"),
            (base + "mazars 1e-4 0.5 2000 1.34 2537 1\n",
             "expected: mazars K0 AT BT AC BC"),
            (base + "mazars abc 0.5 2000 1.34 2537\n", "not a number"),
            (base + "mazars 1e-4 0.5 2000 1.34 2537\n"
                   "plastic 100 100\n",
             "'mazars' cannot be combined with 'plastic'"),
            (base + "mazars 1e-4 0.5 2000 1.34 2537\nhyperelastic\n",
             "'mazars' cannot be combined with 'hyperelastic'"),
            (base + "mazars 1e-4 0.5 2000 1.34 2537\n"
                   "expansion 1e-5 300\n",
             "'mazars' cannot be combined with 'expansion'"),
            (base + "mazars 1e-4 0.5 2000 1.34 2537\nfriction 2 0 0.1\n",
             "'friction' cannot be combined with 'mazars'"),
        ]
        for text, message in bad:
            with self.subTest(message=message):
                result = run(text)
                self.assertEqual((result.returncode, result.stdout), (2, ""),
                                 result.stderr)
                self.assertIn(message, result.stderr)

    def test_mazars_nonconvergence_fails_cleanly(self):
        nodes, elements = grid(2, 2, 1.0, 0.2)
        fixes = {}
        for j in range(3):
            fixes[(j * 3, 0)] = 0.0
        fixes[(0, 1)] = 0.0
        forces = {}
        for j in range(3):
            node = j * 3 + 2
            forces[(node, 0)] = 1.0 * (0.5 if j in (0, 2) else 1.0)
        text = model_text(nodes, elements, fixes, forces, self.E, self.NU,
                          self.T, mazars=self.PARAMS, fractions=[1.0])
        result = run(text)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("fraction 1.0", result.stderr)
        self.assertIn("iteration", result.stderr)
        self.assertTrue("line search" in result.stderr
                        or "did not converge" in result.stderr)


def neo_hookean_uniaxial(e, nu, lam_x):
    """Independent homogeneous uniaxial plane-stress oracle for the
    compressible neo-Hookean law. Returns t=lam_y=lam_z, Pxx, sigma_xx, J, W."""
    mu = e / (2.0 * (1.0 + nu))
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    def residual(t):
        return mu * t * t + lam * math.log(lam_x * t * t) - mu

    lo, hi = 1e-8, 10.0
    while residual(lo) > 0.0:
        lo *= 0.1
    while residual(hi) < 0.0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    t = 0.5 * (lo + hi)
    j = lam_x * t * t
    ln_j = math.log(j)
    pxx = mu * (lam_x - t * t / lam_x)
    sxx = mu * (lam_x * lam_x - t * t) / j
    energy = 0.5 * mu * (lam_x * lam_x + 2.0 * t * t - 3.0) \
        - mu * ln_j + 0.5 * lam * ln_j * ln_j
    return t, pxx, sxx, j, energy


class Hyperelasticity(Base):
    E, NU, T = 1000.0, 0.3, 0.1

    def uniaxial_text(self, lam_x=1.3, nx=2, ny=2, width=1.0, height=0.5,
                      fractions=None):
        nodes, elements = grid(nx, ny, width, height)
        left = [j * (nx + 1) for j in range(ny + 1)]
        right = [j * (nx + 1) + nx for j in range(ny + 1)]
        fixes = {(n, 0): 0.0 for n in left}
        fixes[(left[0], 1)] = 0.0
        displacement = (lam_x - 1.0) * width
        for n in right:
            fixes[(n, 0)] = displacement
        return model_text(nodes, elements, fixes, {}, self.E, self.NU, self.T,
                          hyperelastic=True, fractions=fractions), \
            nodes, elements, left, right

    def single_triangle(self, options, *, x=None, y=None, shear=0.0,
                        young=1e8, nu=0.25, thickness=1.0):
        fixes = {(0, 0): 0, (0, 1): 0, (1, 1): 0, (2, 0): shear}
        if x is not None:
            fixes[1, 0] = x
        if y is not None:
            fixes[2, 1] = y
        loads = {(1, 0): 1.0} if x is None else {}
        text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], fixes, loads,
                          young, nu, thickness, hyperelastic=True)
        result = run(text, options)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, _, info = parse(result.stdout)
        return rows, parse_hyperelastic_states(result.stderr)[1.0], info

    def test_small_strain_energy_and_free_equations(self):
        for options in ((), ("--direct",)):
            with self.subTest(options=options, case="extension"):
                _, state, _ = self.single_triangle(options, x=8e-9, y=0)
                # Independent 60-digit plane-stress thickness solve.
                self.assertAlmostEqual(state["energy_J"], 1.7066666595871605e-9, delta=1e-22)
            with self.subTest(options=options, case="shear"):
                rows, state, _ = self.single_triangle(options, x=0, y=0, shear=1e-8)
                self.assertAlmostEqual(state["energy_J"], 1e-9, delta=1e-22)
                self.assertAlmostEqual(rows[2][4], 0.2, delta=1e-14)
            with self.subTest(options=options, case="force"):
                rows, _, _ = self.single_triangle(options, y=0)
                self.assertAlmostEqual(rows[1][2], 1.875e-8, delta=1e-15)
                self.assertAlmostEqual(rows[1][4], 0, delta=1e-13)
            with self.subTest(options=options, case="free contraction"):
                rows, _, _ = self.single_triangle(options, x=1e-7)
                self.assertAlmostEqual(rows[2][3], -2.5e-8, delta=2e-15)
                self.assertAlmostEqual(rows[2][5], 0, delta=1e-13)

    def test_energy_survives_intermediate_underflow(self):
        # Simple shear of the unit right triangle: U = E h gamma^2 / 10.
        # Either gamma^2 or the energy per unit volume may underflow.
        cases = ((1e180, 1.0, 1e-165, 1e-151),
                 (1e-307, 1e307, 1e-8, 1e-17),
                 (1e-300, 1e300, 1e-12, 1e-25),
                 (1e-180, 1e180, 1e-75, 1e-151))
        for young, thickness, shear, expected in cases:
            for options in ((), ("--direct",)):
                with self.subTest(young=young, options=options):
                    _, state, _ = self.single_triangle(
                        options, x=0, y=0, shear=shear, young=young, thickness=thickness)
                    self.assertAlmostEqual(state["energy_J"] / expected, 1.0, delta=1e-13)

    def test_orientation_before_gradient_normalization(self):
        # -49 * (1/49) rounds above -1. Cross terms make the
        # exact signed area either zero or strictly negative.
        for side in (49, 98, 49 / 128):
            for shear in (0, side / 49 * 2.0**-22):
                nodes = [(0, 0), (side, 0), (0, side)]
                fixes = {(0, 0): 0, (0, 1): 0, (1, 0): -side, (1, 1): shear,
                         (2, 0): shear, (2, 1): 0}
                for order in itertools.permutations(range(3)):
                    text = model_text(nodes, [order], fixes, {}, 1000, 0, 1,
                                      hyperelastic=True)
                    for options in ((), ("--direct",)):
                        with self.subTest(side=side, shear=shear, order=order, options=options):
                            result = run(text, options)
                            self.assertEqual(result.returncode, 1, result.stderr)
                            self.assertEqual(result.stdout, "")
                            self.assertIn("non-positive determinant", result.stderr)

    def test_oblique_edge_orientation_with_small_positive_control(self):
        # The deformed edges (3,4) and (6,8+offset) have signed
        # double area 3*offset. The reference double area is 25.
        nodes = [(12, -9), (15, -5), (8, -6)]
        for offset in (0, -2.0**-40, 2.0**-49, 0.125):
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0,
                     (2, 0): 10, (2, 1): 5 + offset}
            for order in itertools.permutations(range(3)):
                text = model_text(nodes, [order], fixes, {}, 1000, 0, 1,
                                  hyperelastic=True)
                with self.subTest(offset=offset, order=order):
                    result = run(text)
                    # The small positive offset lies inside the orientation error bound.
                    if offset == 0.125:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        state = parse_hyperelastic_states(result.stderr)[1.0]
                        self.assertAlmostEqual(state["min_J"], 3 * offset / 25, delta=1e-14)
                    else:
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertEqual(result.stdout, "")
                        self.assertIn("non-positive determinant", result.stderr)

    def test_compensated_determinant_rejects_singular_and_reversed(self):
        cases = ((6.106226635438361e-16, 0.33333333333333354, 0.46875, -0.84375),
                 (-0.95, 0.027000000000000024, 1, -0.46))
        for x, b, c, y in cases:
            det = (1 + Fraction(x)) * (1 + Fraction(y)) - Fraction(b) * Fraction(c)
            self.assertLessEqual(det, 0)
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): x, (1, 1): c,
                     (2, 0): b, (2, 1): y}
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                              fixes, {}, 1000, 0, 1, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(det=det, options=options):
                    result = run(text, options)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("non-positive determinant", result.stderr)

    def test_tiny_shear_after_quarter_turn(self):
        # R F has a diagonal entry r*s that disappears if H22 is
        # first rounded to -1. Both signs admit exact nodal data.
        mu = 4e29
        for r, shear in itertools.product((1, -1), (1e-18, -1e-18)):
            nodes = [(0, 0), (1, 0), (r, 1)]
            for rotated in (False, True):
                moves = [(0, 0), (-1, r), (-2*r, r*shear)] if rotated else [
                    (0, 0), (0, 0), (shear, 0)]
                fixes = {(i, j): u for i, pair in enumerate(moves)
                         for j, u in enumerate(pair)}
                for order in itertools.permutations(range(3)):
                    text = model_text(nodes, [order], fixes, {}, 1e30, 0.25, 1,
                                      hyperelastic=True)
                    for options in ((), ("--direct",)):
                        with self.subTest(r=r, shear=shear, rotated=rotated,
                                          order=order, options=options):
                            result = run(text, options)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            rows, stress, _ = parse(result.stdout)
                            state = parse_hyperelastic_states(result.stderr)[1.0]
                            tau = mu * shear
                            force = (r if rotated else 1) * tau / 2
                            self.assertAlmostEqual(state["energy_J"]/(tau*shear/4), 1, delta=1e-13)
                            self.assertAlmostEqual(stress[0][2]/tau, -1 if rotated else 1, delta=1e-13)
                            self.assertAlmostEqual(stress[0][int(rotated)]/(tau*shear), 1, delta=1e-13)
                            self.assertAlmostEqual(rows[2][4+int(rotated)]/force, 1, delta=1e-13)

    def test_oblique_triangle_shear_after_half_turn(self):
        # Both sets of nodal displacements are exactly related by a half
        # turn. Neither the area ratio nor the thickness detects shear.
        for x, height in ((0.75, 0.9), (0.625, 1.1)):
            nodes = [(0, 0), (1, 0), (x, height)]
            shift = 2.0**-50
            shear = -Fraction(shift) / Fraction(height)
            mu = Fraction(1e30)*2/5
            energy = float(mu * shear**2 * Fraction(height) / 4)
            for sign in (1, -1):
                fixes = {(0, 0): 0, (0, 1): 0, (1, 0): sign-1, (1, 1): 0,
                         (2, 0): (sign-1)*x - sign*shift, (2, 1): (sign-1)*height}
                for order in itertools.permutations(range(3)):
                    text = model_text(nodes, [order], fixes, {}, 1e30, 0.25, 1,
                                      hyperelastic=True)
                    for options in ((), ("--direct",)):
                        with self.subTest(x=x, sign=sign, order=order, options=options):
                            result = run(text, options)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            rows, stress, _ = parse(result.stdout)
                            state = parse_hyperelastic_states(result.stderr)[1.0]
                            self.assertAlmostEqual(state["energy_J"]/energy, 1, delta=1e-13)
                            self.assertAlmostEqual(stress[0][2]/float(mu*shear), 1, delta=1e-13)
                            self.assertAlmostEqual(rows[2][4]/float(sign*mu*shear/2),
                                                   1, delta=1e-13)

    def test_oblique_triangle_compression_after_half_turn(self):
        height, shift = 0.9, 2.0**-50
        nodes = [(0, 0), (1, 0), (0.75, height)]
        # At this strain the linear limit is accurate to a few ulps.
        strain = -float(Fraction(shift)/Fraction(height))
        sigma = 1e30 * strain / (1 - 0.25**2)
        energy = height * sigma * strain / 4
        for sign in (1, -1):
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): sign-1, (1, 1): 0,
                     (2, 0): (sign-1)*0.75, (2, 1): (sign-1)*height - sign*shift}
            for order in itertools.permutations(range(3)):
                text = model_text(nodes, [order], fixes, {}, 1e30, 0.25, 1,
                                  hyperelastic=True)
                for options in ((), ("--direct",)):
                    with self.subTest(sign=sign, order=order, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        rows, stress, _ = parse(result.stdout)
                        state = parse_hyperelastic_states(result.stderr)[1.0]
                        self.assertAlmostEqual(state["energy_J"]/energy, 1, delta=1e-13)
                        self.assertAlmostEqual(stress[0][1]/sigma, 1, delta=1e-13)
                        self.assertAlmostEqual(rows[2][5]/(sign*sigma/2), 1, delta=1e-13)

    def test_rotated_triangle_independent_of_connectivity(self):
        fixes = {(0, 0): 0, (0, 1): 0, (1, 0): -2, (1, 1): -2e-8,
                 (2, 0): 2e-8, (2, 1): -2}
        for order in itertools.permutations(range(3)):
            text = model_text([(0, 0), (1, 0), (0, 1)], [order],
                              fixes, {}, 1e30, 0, 1, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(order=order, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows, stress, _ = parse(result.stdout)
                    state = parse_hyperelastic_states(result.stderr)[1.0]
                    self.assertAlmostEqual(state["energy_J"], 0.02, delta=1e-15)
                    self.assertAlmostEqual(stress[0][2], 0, delta=1e-6)
                    for i in (0, 1):
                        self.assertAlmostEqual(stress[0][i], 2e14, delta=2)
                        self.assertAlmostEqual(rows[i + 1][4 + i], -1e14, delta=1)

    def test_oblique_rotation_preserves_sub_ulp_strain(self):
        # The 3-4-5 rotation is exact in nodal coordinates, but its
        # entries cannot be stored exactly after division by the side.
        nodes = [(0, 0), (5, 0), (0, 5)]
        for delta in (0, 2.0**-32, 2.0**-48, 2.0**-60, 2.0**-100):
            for order in itertools.permutations(range(3)):
                for options in ((), ("--direct",)):
                    with self.subTest(delta=delta, order=order, options=options):
                        values = []
                        for moves in ([(5*delta, 0), (0, 0), (0, 0)],
                                      [(3*delta, 4*delta), (-2, 4), (-4, -2)]):
                            fixes = {(i, j): u for i, pair in enumerate(moves)
                                     for j, u in enumerate(pair)}
                            text = model_text(nodes, [order], fixes, {}, 1e30, 0.25, 1,
                                              hyperelastic=True)
                            result = run(text, options)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            rows, stress, _ = parse(result.stdout)
                            state = parse_hyperelastic_states(result.stderr)[1.0]
                            values.append((state["energy_J"], stress[0], rows))
                        (energy, initial, ref), (actual, final, rotated) = values
                        self.assertAlmostEqual(actual, energy, delta=energy*1e-13)
                        xx, yy, xy, vm = initial
                        expected = ((9*xx + 16*yy - 24*xy)/25,
                                    (16*xx + 9*yy + 24*xy)/25,
                                    (12*(xx-yy) - 7*xy)/25, vm)
                        for value, want in zip(final, expected):
                            self.assertAlmostEqual(value, want, delta=vm*1e-13)
                        for before, after in zip(ref, rotated):
                            x, y = before[4:6]
                            tol = math.hypot(x, y)*1e-13
                            self.assertAlmostEqual(after[4], (3*x-4*y)/5, delta=tol)
                            self.assertAlmostEqual(after[5], (4*x+3*y)/5, delta=tol)

    def test_objectivity_under_rational_rotation(self):
        # F = [[a,-b],[b,a]]. The binary64 inputs are related exactly
        # by a rotation with cosine 3/5 and sine 4/5.
        pairs = [(-0.010393191864005003, -0.14379974023233855),
                 (-0.29119612293253216, 0.7054056023693929)]
        (a, b), (u, v) = [(1 + Fraction(x), Fraction(y)) for x, y in pairs]
        self.assertEqual((5*u, 5*v), (3*a - 4*b, 4*a + 3*b))
        # Check each rounded input using its own exact determinant.
        # Rounding sin and cos can introduce a real strain in the input.
        for i in range(64):
            angle = math.tau * (i + 0.125) / 64
            pairs.append((math.cos(angle) - 1, math.sin(angle)))
        for x, y in pairs:
            delta = float((1 + Fraction(x))**2 + Fraction(y)**2 - 1)
            # nu=0, J=1+delta. Higher terms in delta-log(1+delta)
            # are negligible at the tested tolerance.
            energy = 1e30 * delta**2 / 8
            stress = 5e29 * delta / (1 + delta)
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): x, (1, 1): y,
                     (2, 0): -y, (2, 1): x}
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                              fixes, {}, 1e30, 0, 1, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(x=x, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows, stresses, _ = parse(result.stdout)
                    state = parse_hyperelastic_states(result.stderr)[1.0]
                    self.assertAlmostEqual(state["energy_J"] / energy, 1, delta=1e-14)
                    for i, component in enumerate((1 + x, y)):
                        self.assertAlmostEqual(stresses[0][i] / stress, 1, delta=1e-14)
                        self.assertAlmostEqual(2 * rows[1][4+i] / stress, component, delta=1e-14)

    def test_scaled_compression_cannot_cross_thickness_fold_by_rounding(self):
        from decimal import Decimal, localcontext
        nu = -0.017498
        for side in (59, 118, 59/128):
            y = -58.999999999892886 * (side/59)
            with localcontext() as ctx:
                ctx.prec = 85
                r = 2*Decimal(nu)/(1-2*Decimal(nu))
                turn = (-r/2).sqrt()
                exact = (Decimal(side) + Decimal(y))/Decimal(side)
                rounded = 1 + Decimal(y/side)
                self.assertGreater(turn*turn - 1 + r*(exact*turn).ln(), 0)
                self.assertLess(turn*turn - 1 + r*(rounded*turn).ln(), 0)
            for order in itertools.permutations(range(3)):
                fixes = {(i, j): 0 for i in range(3) for j in range(2)}
                fixes[2, 1] = y
                text = model_text([(0, 0), (side, 0), (0, side)], [order], fixes,
                                  {}, 1000, nu, 1, hyperelastic=True)
                for options in ((), ("--direct",)):
                    with self.subTest(side=side, order=order, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertEqual(result.stdout, "")
                        self.assertIn("determinant", result.stderr)

    def test_resolved_scaled_compression_above_thickness_fold(self):
        # The edge displacement and J2=2^-38 are both exactly representable.
        # The larger stable root satisfies the normalized thickness equation.
        side, nu = 59, -0.017498
        j2 = 2.0**-38
        fixes = {(i, j): 0 for i in range(3) for j in range(2)}
        fixes[2, 1] = side*(j2 - 1)
        for order in itertools.permutations(range(3)):
            text = model_text([(0, 0), (side, 0), (0, side)], [order], fixes,
                              {}, 1000, nu, 1, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(order=order, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    state = parse_hyperelastic_states(result.stderr)[1.0]
                    t = state["min_thickness"]
                    self.assertGreater(t*t, -nu/(1-2*nu))
                    self.assertAlmostEqual(state["min_J"]/t/j2, 1, delta=1e-12)
                    self.assertAlmostEqual(t*t - 1 + 2*nu/(1-2*nu)*math.log(j2*t),
                                           0, delta=1e-13)

    def test_auxetic_thickness_turning_point(self):
        # The normalized equation has a minimum at t²=-nu/(1-2nu).
        # The first input has no root and the second has two roots
        # too close to distinguish reliably. Check both sides as well.
        from decimal import Decimal, localcontext
        for nu, base in ((-0.17, -0.910082549178253), (-0.5, -0.55373967970314)):
            for offset in (0, -1e-6, 1e-11, 1e-5):
                y = base + offset
                with localcontext() as ctx:
                    ctx.prec = 85
                    n, d = Decimal(nu), 1 + Decimal(y)
                    r = 2*n/(1-2*n)
                    lo, hi = (-r/2).sqrt(), Decimal(1)
                    minimum = lo*lo - 1 + r*(d*lo).ln()
                    self.assertEqual(minimum < 0, offset > 0 or (offset == 0 and nu == -0.5))
                    if offset == 1e-5:
                        for _ in range(160):
                            t = (lo + hi)/2
                            if t*t - 1 + r*(d*t).ln() < 0:
                                lo = t
                            else:
                                hi = t
                        mu = 500/(1+n)
                        reaction = float(mu*(d-t*t/d)/2)
                        sigma = float(mu*(1-t*t)/(d*t))
                fixes = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0,
                         (2, 0): 0, (2, 1): y}
                text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], fixes,
                                  {}, 1000, nu, 1, hyperelastic=True)
                for options in ((), ("--direct",)):
                    with self.subTest(nu=nu, offset=offset, options=options):
                        result = run(text, options)
                        if offset != 1e-5:
                            self.assertEqual(result.returncode, 1, result.stderr)
                            self.assertEqual(result.stdout, "")
                            expected = {-1e-6: "no stable positive thickness",
                                        0: "unresolved thickness minimum",
                                        1e-11: "unresolved thickness root"}
                            self.assertIn(expected[offset], result.stderr)
                        else:
                            self.assertEqual(result.returncode, 0, result.stderr)
                            rows, stresses, _ = parse(result.stdout)
                            state = parse_hyperelastic_states(result.stderr)[1.0]
                            self.assertAlmostEqual(state["min_thickness"]/float(t), 1, delta=1e-10)
                            self.assertAlmostEqual(stresses[0][0]/sigma, 1, delta=1e-9)
                            self.assertAlmostEqual(rows[2][5]/reaction, 1, delta=1e-9)

    def test_auxetic_stress_resolution_independent_of_energy(self):
        # At h=-(1+nu)/3 the first two orders of the biaxial
        # stress nearly cancel although the energy remains resolved.
        # Nearby compressions retain opposite, well-resolved signs.
        from decimal import Decimal, localcontext
        for power in (30, 40, 48, 50, 52, 53):
            eps = 2.0**-power
            nu, young = -1 + eps, 2.0**(2*power)
            for ratio in (0.25, 1/3, 0.4):
                h = -eps * ratio
                fixes = {(0, 0): 0, (0, 1): 0, (1, 0): h, (1, 1): 0,
                         (2, 0): 0, (2, 1): h}
                text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], fixes,
                                  {}, young, nu, 1, hyperelastic=True)
                with localcontext() as ctx:
                    ctx.prec = 115
                    a, n = 1 + Decimal(h), Decimal(nu)
                    mu = Decimal(young)/(2*(1+n))
                    lam = 2*mu*n/(1-2*n)
                    t = Decimal(1)
                    for _ in range(10):
                        t -= (mu*(t*t-1)+lam*(a*a*t).ln())/(2*mu*t+lam/t)
                    sigma = float(mu*(a*a-t*t)/(a*a*t))
                    reaction = float(mu*(a*a-t*t)/(2*a))
                for options in ((), ("--direct",)):
                    with self.subTest(power=power, ratio=ratio, options=options):
                        result = run(text, options)
                        if ratio == 1/3:
                            self.assertEqual(result.returncode, 1, result.stderr)
                            self.assertEqual(result.stdout, "")
                            self.assertIn("auxetic stress cancellation", result.stderr)
                        else:
                            self.assertEqual(result.returncode, 0, result.stderr)
                            rows, stresses, _ = parse(result.stdout)
                            self.assertAlmostEqual(stresses[0][0]/sigma, 1, delta=1e-11)
                            self.assertAlmostEqual(rows[1][4]/reaction, 1, delta=1e-11)

    def test_unresolved_auxetic_energy_cancellation(self):
        # The stable thickness root exists. The quadratic and cubic
        # energies cancel to within the uncertainty of their evaluation.
        for power, steps in ((53, 1), (52, 1), (50, 3), (48, 0)):
            strain = -2.0**(-power-1)
            for _ in range(steps):
                strain = math.nextafter(strain, -math.inf)
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): strain, (1, 1): 0,
                     (2, 0): 0, (2, 1): strain}
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], fixes, {},
                              2.0**(3*power), -1 + 2.0**-power, 1, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(power=power, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("stored energy cancellation", result.stderr)

    def test_cancellation_between_signed_element_energies(self):
        # The first T3 stores -0.98166024827555 J. The second stores
        # E/10 in unit shear. Check both signs away from cancellation.
        nodes = [(0, 0), (1, 0), (0, 1), (2, 0), (3, 0), (2, 1)]
        fixes = {(i, j): 0 for i in range(6) for j in range(2)}
        fixes[1, 0] = fixes[2, 1] = -0.08
        fixes[5, 0] = 1
        for offset in (0, -0.01, 0.01):
            text = model_text(nodes, [(0, 1, 2), (3, 4, 5)], fixes, {},
                              1000, -0.9, 1, hyperelastic=True,
                              materials={1: (9.816602482755465 + 10*offset, 0.25)})
            for options in ((), ("--direct",)):
                with self.subTest(offset=offset, options=options):
                    result = run(text, options)
                    if offset == 0:
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertEqual(result.stdout, "")
                        self.assertIn("stored energy cancellation", result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        state = parse_hyperelastic_states(result.stderr)[1.0]
                        self.assertAlmostEqual(state["energy_J"], offset, delta=1e-11)

    def test_auxetic_distortion_below_diagonal_roundoff(self):
        # The two triangles are related by a scaled 45 degree rotation.
        # In the first basis s +/- a rounds to s, losing the entire
        # normal difference. In the second the shear remains resolved.
        s = 2.0**-60
        for sign in (-1, 1):
            a = sign * 2.0**-114
            for rotated in (False, True):
                nodes = ([(0, 0), (1, 1), (-1, 1)] if rotated else
                         [(0, 0), (1, 0), (0, 1)])
                moves = [(2*a, 0) if rotated else (a, -a)]
                moves.extend((s*x, s*y) for x, y in nodes[1:])
                fixes = {(i, j): value for i, pair in enumerate(moves)
                         for j, value in enumerate(pair)}
                for order in itertools.permutations(range(3)):
                    text = model_text(nodes, [order], fixes, {}, 2.0**60,
                                      -1 + 2.0**-53, 0.5 if rotated else 1,
                                      hyperelastic=True)
                    for options in ((), ("--direct",)):
                        with self.subTest(sign=sign, rotated=rotated, order=order, options=options):
                            result = run(text, options)
                            if not rotated:
                                self.assertNotEqual(result.returncode, 0)
                                self.assertEqual(result.stdout, "")
                                self.assertIn("unresolved nominal distortion", result.stderr)
                            else:
                                self.assertEqual(result.returncode, 0, result.stderr)
                                _, stress, _ = parse(result.stdout)
                                xx, yy, xy, vm = stress[0]
                                self.assertAlmostEqual(xx, 0.51171875, delta=1e-13)
                                self.assertAlmostEqual(yy, xx, delta=1e-13)
                                self.assertAlmostEqual(xy, -sign * 0.5, delta=1e-13)
                                self.assertAlmostEqual(vm, math.sqrt(xx*xx + 0.75), delta=1e-13)

    def test_auxetic_energy_near_minus_one(self):
        from decimal import Decimal, localcontext
        for exponent in (40, 50, 52, 53):
            nu = -1 + 2.0**-exponent
            for strain in (2.0**-60, -2.0**-60, 2.0**-35, -2.0**-35):
                with localcontext() as ctx:
                    ctx.prec = 110
                    n = Decimal(nu)
                    a = 1 + Decimal(strain)
                    mu = Decimal(2)**120 / (2*(1+n))
                    lam = 2*mu*n/(1-2*n)
                    t = Decimal(1)
                    for _ in range(10):
                        log_j = (a*a*t).ln()
                        t -= (mu*(t*t-1) + lam*log_j)/(2*mu*t + lam/t)
                    log_j = (a*a*t).ln()
                    expected = float((mu*(2*a*a+t*t-3-2*log_j) + lam*log_j**2)/4)
                for options in ((), ("--direct",)):
                    with self.subTest(nu=nu, strain=strain, options=options):
                        _, state, _ = self.single_triangle(
                            options, x=strain, y=strain, young=2.0**120, nu=nu)
                        self.assertAlmostEqual(state["energy_J"]/expected, 1, delta=1e-11)

    def test_thin_plane_stress_keeps_squared_thickness(self):
        # nu=1/4 gives lambda=mu. Solve for t from the fixed point
        # t=exp(1-t²)/J2, contractive for these small thickness stretches.
        from decimal import Decimal, localcontext
        for power in (20, 28, 30, 40):
            with localcontext() as ctx:
                ctx.prec = 90
                a = Decimal(2) ** -power
                d = 1 + Decimal(2) ** (2*power + 1)
                t = 1 / (a*d)
                for _ in range(12):
                    t = (1 - t*t).exp() / (a*d)
                mu = Decimal('1e20')
                reaction = float(mu * (a - t*t/a) / 2)
                stress = float(mu * (a*a - t*t) / (a*d*t))
            for axis in (0, 1):
                x, y = 2.0**-power - 1, 2.0**(2*power + 1)
                if axis:
                    x, y = y, x
                fixes = {(0, 0): 0, (0, 1): 0, (1, 0): x, (1, 1): 0,
                         (2, 0): 0, (2, 1): y}
                text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], fixes,
                                  {}, 2.5e20, 0.25, 1, hyperelastic=True)
                for options in ((), ("--direct",)):
                    with self.subTest(power=power, axis=axis, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        rows, stresses, _ = parse(result.stdout)
                        state = parse_hyperelastic_states(result.stderr)[1.0]
                        self.assertAlmostEqual(state["min_thickness"]/float(t), 1, delta=1e-12)
                        self.assertAlmostEqual(rows[1+axis][4+axis]/reaction, 1, delta=1e-12)
                        self.assertAlmostEqual(stresses[0][axis]/stress, 1, delta=1e-12)

    def test_small_normal_reaction_with_large_transverse_stretch(self):
        # nu=0 gives P11 = mu*(a-1/a) independently of the other stretch.
        for axis in (0, 1):
            for transverse in (1, -0.5, 3):
                x, y = (1e-20, transverse) if axis == 0 else (transverse, 1e-20)
                for options in ((), ("--direct",)):
                    with self.subTest(axis=axis, transverse=transverse, options=options):
                        rows, _, _ = self.single_triangle(options, x=x, y=y, young=1e20, nu=0)
                        self.assertAlmostEqual(rows[1+axis][4+axis], 0.5, delta=1e-14)

    def test_thickness_correction_after_linear_poisson_cancellation(self):
        # nu=1/4, H=diag(-h,4h). The thickness equation gives
        # t²-1 = -2h + 19h²/3 + O(h³), so sigma11 tends to -16 Pa
        # with mu=3/h². The same holds with the two axes exchanged.
        for power in (52, 60, 100, 300):
            h = 2.0**-power
            for axis in (0, 1):
                x, y = (-h, 4*h) if axis == 0 else (4*h, -h)
                fixes = {(0, 0): 0, (0, 1): 0, (1, 0): x, (1, 1): 0,
                         (2, 0): 0, (2, 1): y}
                text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], fixes,
                                  {}, 7.5 / (h*h), 0.25, 1, hyperelastic=True)
                for options in ((), ("--direct",)):
                    with self.subTest(power=power, axis=axis, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        rows, stresses, _ = parse(result.stdout)
                        self.assertAlmostEqual(rows[1+axis][4+axis], -8, delta=1e-12)
                        self.assertAlmostEqual(stresses[0][axis], -16, delta=1e-12)

    def test_quartic_nominal_reaction_and_cauchy_stress(self):
        # F = [[1-h,s],[-s,1]], h=s²/2. For nu=0, J=1+h and
        # P11 = -mu*h²/J, sigma11 = mu*h²/J. Swap axes as well.
        for power in (28, 30, 40, 180):
            s = 2.0**-power
            h = s*s / 2
            young = 2.0**(4*power + 4)
            for axis in (0, 1):
                fixes = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): -s,
                         (2, 0): s, (2, 1): 0}
                fixes[axis + 1, axis] = -h
                for order in itertools.permutations(range(3)):
                    text = model_text([(0, 0), (1, 0), (0, 1)], [order], fixes,
                                      {}, young, 0, 1, hyperelastic=True)
                    for options in ((), ("--direct",)):
                        with self.subTest(power=power, axis=axis, order=order, options=options):
                            result = run(text, options)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            rows, stress, _ = parse(result.stdout)
                            self.assertAlmostEqual(rows[axis+1][axis+4], -1, delta=1e-13)
                            self.assertAlmostEqual(stress[0][axis], 2, delta=1e-13)

    def test_quartic_reaction_retains_determinant_roundoff(self):
        # The second diagonal increment changes J to 1+2h-h².
        # Its last term survives in P11 = mu*(-3h²+h³)/J.
        for power in (28, 30, 40, 180):
            s = 2.0**-power
            h = s*s / 2
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): -h, (1, 1): -s,
                     (2, 0): s, (2, 1): h}
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], fixes,
                              {}, 2.0**(4*power + 4), 0, 1, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(power=power, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows, stress, _ = parse(result.stdout)
                    self.assertAlmostEqual(rows[1][4], -3, delta=1e-13)
                    self.assertAlmostEqual(stress[0][0], 2, delta=1e-13)

    def test_skew_cubic_nominal_reactions_survive_underflow(self):
        # For F = [[1,s],[-s,1]], nu = 0, J = 1+s², t = 1.
        # P12 = -P21 = mu*s³/J. Form the oracle before rounding.
        young, thickness = 1e200, 1e150
        for shear in (1e-107, 1e-110, -1e-110, 1e-150):
            s = Fraction(shear)
            factor = Fraction(young) * Fraction(thickness) / 4
            reaction = float(factor * s**3 / (1 + s*s))
            normal = float(factor * s**2 / (1 + s*s))
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): -shear,
                     (2, 0): shear, (2, 1): 0}
            for order in itertools.permutations(range(3)):
                text = model_text([(0, 0), (1, 0), (0, 1)], [order], fixes, {},
                                  young, 0, thickness, hyperelastic=True)
                for options in ((), ("--direct",)):
                    with self.subTest(shear=shear, order=order, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        rows, _, _ = parse(result.stdout)
                        for value, expected in ((rows[1][5], -reaction), (rows[2][4], reaction),
                                                (rows[1][4], normal), (rows[2][5], normal)):
                            self.assertAlmostEqual(value / expected, 1, delta=1e-13)

    def test_skew_gradient_under_superposed_half_turn(self):
        for sign in (1, -1):
            for options in ((), ("--direct",)):
                with self.subTest(sign=sign, options=options):
                    fixes = {(0, 0): 0, (0, 1): 0, (1, 0): sign - 1,
                             (1, 1): sign * 2e-8, (2, 0): -sign * 2e-8,
                             (2, 1): sign - 1}
                    text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                                      fixes, {}, 1e30, 0, 1, hyperelastic=True)
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows, stress, _ = parse(result.stdout)
                    state = parse_hyperelastic_states(result.stderr)[1.0]
                    self.assertAlmostEqual(state["energy_J"], 0.02, delta=1e-15)
                    for i in (0, 1):
                        self.assertAlmostEqual(stress[0][i], 2e14, delta=2)
                        self.assertAlmostEqual(rows[i + 1][4 + i], sign * 1e14, delta=1)

    def test_skew_gradient_under_superposed_quarter_turns(self):
        gamma = 2.0 ** -28
        for sign in (1, -1):
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): -1 - sign * gamma,
                     (1, 1): sign, (2, 0): -sign, (2, 1): -1 - sign * gamma}
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                              fixes, {}, 2.0 ** 100, 0, 1, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(sign=sign, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    state = parse_hyperelastic_states(result.stderr)[1.0]
                    self.assertAlmostEqual(state["energy_J"], 2.0 ** -15, delta=1e-18)

    def test_nonzero_fraction_must_not_erase_load_or_displacement(self):
        for force in (False, True):
            fixes = {(i, j): 0 for i in range(3) for j in range(2)}
            loads = {}
            if force:
                del fixes[1, 0]
                loads[1, 0] = 1e-200
            else:
                fixes[1, 0] = 1e-200
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                              fixes, loads, 1, 0, 1, fractions=[1e-200], hyperelastic=True)
            with self.subTest(force=force):
                result = run(text, ())
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("leaves the f64 range", result.stderr)

    def test_fraction_scaling_requires_normal_targets(self):
        # The side and fraction cancel in the exact shear gradient.
        # At power 537 the target rounds from 1.375 to 1 subnormal quanta.
        shear = 1.375 * 2.0**-537
        young = 2.0**500
        for power in (480, 485, 486, 537):
            side = 2.0**-power
            nodes = [(0, 0), (side, 0), (0, side)]
            for force in (False, True):
                if force and power <= 485:
                    continue
                fixes = {(i, j): 0 for i in range(3) for j in range(2)}
                loads = {}
                if force:
                    del fixes[2, 0]
                    loads[2, 0] = -shear
                else:
                    fixes[2, 0] = shear
                text = model_text(nodes, [(0, 1, 2)], fixes, loads, young, 0,
                                  2.0**(2*power-100), fractions=[side], hyperelastic=True)
                for options in ((), ("--direct",)):
                    with self.subTest(power=power, force=force, options=options):
                        result = run(text, options)
                        if power > 485:
                            self.assertNotEqual(result.returncode, 0)
                            self.assertEqual(result.stdout, "")
                            target = "applied force" if force else "prescribed displacement"
                            self.assertIn(target + " leaves the f64 range", result.stderr)
                        else:
                            self.assertEqual(result.returncode, 0, result.stderr)
                            _, stress, _ = parse(result.stdout)
                            state = parse_hyperelastic_states(result.stderr)[side]
                            tau = young * shear / 2
                            self.assertAlmostEqual(stress[0][2]/tau, 1, delta=1e-13)
                            energy = tau * shear * 2.0**-102
                            self.assertAlmostEqual(state["energy_J"]/energy, 1, delta=1e-13)

    def test_fraction_preserves_prescribed_edge_differences(self):
        # A common translation can erase or distort an edge extension
        # even though each scaled displacement is a normal binary64.
        step = 2.0**-52
        for axis, width in itertools.product((0, 1), (1, 2, 8)):
            side = width * step
            nodes = [(0, 0), (side, 0), (0, side)]
            for offset in (0, 1.5 + 2*step):
                fixes = {(i, j): 0 for i in range(3) for j in range(2)}
                for i, point in enumerate(nodes):
                    fixes[i, axis] = offset + point[axis]
                for order in ((0, 1, 2), (2, 0, 1)):
                    text = model_text(nodes, [order], fixes, {}, 1000, 0, 1,
                                      fractions=[1, 0.75], hyperelastic=True)
                    for options in ((), ("--direct",)):
                        with self.subTest(axis=axis, width=width, offset=offset,
                                          order=order, options=options):
                            result = run(text, options)
                            states = parse_hyperelastic_states(result.stderr)
                            self.assertEqual(states[1.0]["min_J"], 2)
                            if offset and width != 8:
                                self.assertNotEqual(result.returncode, 0)
                                self.assertEqual(result.stdout, "")
                                self.assertNotIn(0.75, states)
                                self.assertIn("unresolved prescribed edge displacement",
                                              result.stderr)
                            else:
                                self.assertEqual(result.returncode, 0, result.stderr)
                                self.assertEqual(states[0.75]["min_J"], 1.75)
                                self.assertGreater(states[0.75]["energy_J"], 0)

    def test_fraction_roundoff_cannot_create_stress_after_translation(self):
        # The edge errors are below 1e-10 relative, but overwhelm the
        # quadratic strain of the skew gradient or a rigid rotation.
        skew = 1 + 2.0**-36
        cases = [(2.0**60, 2.0**120, 0, 1, 0, skew, 65536),
                 (15, 210e9, 0.3, 0.01, -8, 16, 699056 + 2.0**-32)]
        for side, young, nu, thickness, diagonal, off, shift in cases:
            nodes = [(0, 0), (side, 0), (0, side)]
            for offset in (0, shift):
                fixes = {(0, 0): offset, (0, 1): 0, (1, 0): offset + diagonal,
                         (1, 1): off, (2, 0): offset - off, (2, 1): diagonal}
                for order in itertools.permutations(range(3)):
                    text = model_text(nodes, [order], fixes, {}, young, nu, thickness,
                                      fractions=[0.75], hyperelastic=True)
                    for options in ((), ("--direct",)):
                        with self.subTest(side=side, offset=offset, order=order, options=options):
                            result = run(text, options)
                            if offset:
                                self.assertNotEqual(result.returncode, 0)
                                self.assertEqual(result.stdout, "")
                                self.assertIn("unresolved stress after fraction scaling", result.stderr)
                            else:
                                self.assertEqual(result.returncode, 0, result.stderr)
                                _, stress, _ = parse(result.stdout)
                                state = parse_hyperelastic_states(result.stderr)[0.75]
                                expected = 0 if diagonal else (0.75*skew)**2 / 2
                                self.assertAlmostEqual(stress[0][3], expected, delta=1e-14)
                                self.assertAlmostEqual(state["energy_J"], expected**2/2, delta=1e-14)

    def test_reject_underflow_of_prescribed_shear_gradient(self):
        fixes = {(i, j): 0 for i in range(3) for j in range(2)}
        fixes[2, 0] = 1e-230
        text = model_text([(0, 0), (1e100, 0), (0, 1e100)], [(0, 1, 2)],
                          fixes, {}, 1e200, 0, 1, hyperelastic=True)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("gradient underflow", result.stderr)

    def test_reject_unresolved_local_stress_or_determinant(self):
        # The reference volume magnifies even a lost local stress. A
        # skew gradient also has a nonzero quadratic determinant change.
        cases = ((1e-307, 1e307, 0.25, 0, 1e-17, 0),
                 (1e-307, 1e307, 0.25, 1e-17, 0, 0),
                 (1e180, 1e180, 0, 0, 1e-165, -1e-165))
        for young, thickness, nu, x, b, c in cases:
            fixes = {(0, 0): 0, (0, 1): 0, (1, 0): x,
                     (1, 1): c, (2, 0): b, (2, 1): 0}
            text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)],
                              fixes, {}, young, nu, thickness, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(x=x, b=b, options=options):
                    result = run(text, options)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("underflow", result.stderr)

    def test_newton_force_preserves_geometric_scale(self):
        # The free horizontal forces cancel globally even before Newton.
        # With E*thickness=1 the lateral and thickness stretches coincide
        # and solve t² + log(2t²) = 1 for every length scale.
        for side, young in ((1e-30, 1e300), (1e-20, 1e300), (1e30, 1e-295)):
            nodes = [(-side, 0), (side, 0), (0, side)]
            fixes = {(0, 1): 0, (1, 1): 0, (2, 0): 0, (2, 1): side}
            for options in ((), ("--direct",)):
                for modulus in (1, young):
                    with self.subTest(side=side, modulus=modulus, options=options):
                        text = model_text(nodes, [(0, 1, 2)], fixes, {}, modulus,
                                          0.25, 1/modulus, hyperelastic=True)
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        rows, _, _ = parse(result.stdout)
                        state = parse_hyperelastic_states(result.stderr)[1.0]
                        t = state["min_thickness"]
                        self.assertAlmostEqual(t*t + math.log(2*t*t), 1, delta=1e-10)
                        for i, sign in enumerate((-1, 1)):
                            self.assertAlmostEqual(1 + sign*rows[i][2]/side, t, delta=1e-10)
                            self.assertLess(abs(rows[i][4])/side, 1e-10)
                        self.assertAlmostEqual(state["energy_J"]/side**2,
                                               0.36789686019621535, delta=1e-10)

    def test_newton_rejects_unrepresentable_free_residual(self):
        side = 1e-30
        nodes = [(-side, 0), (side, 0), (0, side)]
        fixes = {(0, 1): 0, (1, 1): 0, (2, 0): 0, (2, 1): side}
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                text = model_text(nodes, [(0, 1, 2)], fixes, {}, 1, 0.25, 1e-295,
                                  hyperelastic=True)
                result = run(text, options)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("free residual underflow", result.stderr)

    def test_condensation_preserves_modulus_times_thickness(self):
        for options in ((), ("--direct",)):
            for nu, young in ((0.4, 1e-180), (0.25, 1e160)):
                with self.subTest(options=options, nu=nu, young=young):
                    ref, state, _ = self.single_triangle(options, x=0.1, young=1, nu=nu)
                    rows, scaled, _ = self.single_triangle(
                        options, x=0.1, young=young, nu=nu, thickness=1 / young)
                    self.assertAlmostEqual(rows[2][3], ref[2][3], delta=1e-14)
                    self.assertAlmostEqual(rows[1][4], ref[1][4], delta=1e-14)
                    self.assertAlmostEqual(scaled["energy_J"], state["energy_J"], delta=1e-15)

    def test_rotated_isochoric_stretch_with_free_center(self):
        # F = R diag(5/4, 4/5, 1), J = 1, mu = 40 MPa. The nominal
        # forces rotate as vectors, the Cauchy stresses as a tensor.
        nodes = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)]
        elements = [(i, (i + 1) % 4, 4) for i in range(4)]
        for angle in (0.0, 0.3, 1.1, -1.1):
            c, s = math.cos(angle), math.sin(angle)
            fixes = {}
            for i, (x, y) in enumerate(nodes[:4]):
                fixes[i, 0] = 1.25 * c * x - 0.8 * s * y - x
                fixes[i, 1] = 1.25 * s * x + 0.8 * c * y - y
            text = model_text(nodes, elements, fixes, {}, 100e6, 0.25, 1.0,
                              fractions=[0.2, 0.4, 0.6, 0.8, 1.0], hyperelastic=True)
            expected = (22.5e6*c*c - 14.4e6*s*s, 22.5e6*s*s - 14.4e6*c*c, 36.9e6*s*c)
            for options in ((), ("--direct",)):
                with self.subTest(angle=angle, options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows, stresses, _ = parse(result.stdout)
                    state = parse_hyperelastic_states(result.stderr)[1.0]
                    self.assertAlmostEqual(state["energy_J"], 4.05e6, delta=1e-6)
                    for key in ("min_J", "max_J", "min_thickness", "max_thickness"):
                        self.assertAlmostEqual(state[key], 1.0, delta=1e-12)
                    for row in stresses:
                        for value, exact in zip(row[:3], expected):
                            self.assertAlmostEqual(value, exact, delta=1e-5)
                    right = sum(c*rows[i][4] + s*rows[i][5] for i in (1, 2))
                    top = sum(-s*rows[i][4] + c*rows[i][5] for i in (2, 3))
                    self.assertAlmostEqual(right, 18e6, delta=1e-5)
                    self.assertAlmostEqual(top, -18e6, delta=1e-5)

    def test_homogeneous_uniaxial_tension_compression_matches_oracle(self):
        for lam_x, fractions in ((1.3, [0.5, 1.0]), (0.7, [0.5, 1.0])):
            with self.subTest(lam_x=lam_x):
                text, nodes, elements, left, right = self.uniaxial_text(
                    lam_x=lam_x, fractions=fractions)
                result = run(text)
                self.assertEqual(result.returncode, 0, result.stderr)
                out, out_elements, info = parse(result.stdout)
                diag = parse_fraction_diagnostics(result.stderr)
                states = parse_hyperelastic_states(result.stderr)
                area_ref = self.T * 0.5
                volume_ref = self.T * 1.0 * 0.5
                for fraction in fractions:
                    lam = 1.0 + fraction * (lam_x - 1.0)
                    t, pxx, sxx, j, energy = neo_hookean_uniaxial(
                        self.E, self.NU, lam)
                    self.close(diag[fraction]["sum_rx_N"], pxx * area_ref,
                               abs(pxx * area_ref), 1e-8)
                    self.assertAlmostEqual(diag[fraction]["sum_fy_N"], 0.0,
                                           delta=1e-8 * self.E * area_ref)
                    self.close(states[fraction]["energy_J"], energy * volume_ref,
                               abs(energy * volume_ref), 1e-8)
                    self.close(states[fraction]["min_J"], j, j, 1e-8)
                    self.close(states[fraction]["max_J"], j, j, 1e-8)
                    self.close(states[fraction]["min_thickness"], t, t, 1e-8)
                    self.close(states[fraction]["max_thickness"], t, t, 1e-8)
                t, pxx, sxx, j, energy = neo_hookean_uniaxial(
                    self.E, self.NU, lam_x)
                for (x, y), row in zip(nodes, out):
                    self.close(row[2], (lam_x - 1.0) * x,
                               abs((lam_x - 1.0) * 1.0), 1e-10)
                    self.close(row[3], (t - 1.0) * y,
                               abs((t - 1.0) * 0.5), 1e-10)
                for row in out_elements:
                    self.close(row[0], sxx, abs(sxx), 1e-8)
                    self.close(row[1], 0.0, abs(sxx), 1e-8)
                    self.close(row[2], 0.0, abs(sxx), 1e-8)
                    self.close(row[3], abs(sxx), abs(sxx), 1e-8)
                # Reactions on the two vertical edges balance the nominal force.
                left_rx = sum(out[n][4] for n in left)
                right_rx = sum(out[n][4] for n in right)
                self.close(right_rx, pxx * area_ref, abs(pxx * area_ref), 1e-8)
                self.close(left_rx, -pxx * area_ref, abs(pxx * area_ref), 1e-8)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, abs(pxx * area_ref), 1e-8)

    def test_small_strain_matches_linear_plane_stress(self):
        strain = 1e-5
        text_h, nodes, elements, left, right = self.uniaxial_text(
            lam_x=1.0 + strain, fractions=[1.0])
        fixes = {(n, 0): 0.0 for n in left}
        fixes[(left[0], 1)] = 0.0
        for n in right:
            fixes[(n, 0)] = strain * 1.0
        text_l = model_text(nodes, elements, fixes, {}, self.E, self.NU, self.T)
        hyper = run(text_h)
        linear = run(text_l)
        self.assertEqual(hyper.returncode, 0, hyper.stderr)
        self.assertEqual(linear.returncode, 0, linear.stderr)
        h_nodes, h_elements, _ = parse(hyper.stdout)
        l_nodes, l_elements, _ = parse(linear.stdout)
        for hn, ln in zip(h_nodes, l_nodes):
            self.close(hn[2], ln[2], strain, 1e-4)
            self.close(hn[3], ln[3], strain, 1e-4)
        sigma = self.E * strain
        for he, le in zip(h_elements, l_elements):
            self.close(he[0], le[0], sigma, 5e-5)
            self.close(he[1], le[1], sigma, 5e-5)
            self.close(he[2], le[2], sigma, 5e-5)
            self.close(he[0], sigma, sigma, 5e-5)

    def test_cycle_returns_to_reference_and_repeats_intermediate_state(self):
        fractions = [0.5, 1.0, 0.5, 0.0]
        text, nodes, elements, left, right = self.uniaxial_text(
            lam_x=1.3, fractions=fractions)
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, out_elements, info = parse(result.stdout)
        states = parse_hyperelastic_states(result.stderr)
        diag = parse_fraction_diagnostics(result.stderr)
        for row in out:
            self.assertEqual(row[2], 0.0)
            self.assertEqual(row[3], 0.0)
            self.assertEqual(row[4], 0.0)
            self.assertEqual(row[5], 0.0)
        for row in out_elements:
            for value in row:
                self.assertAlmostEqual(value, 0.0, delta=1e-12)
        for value in info["equilibrium"]:
            self.assertAlmostEqual(value, 0.0, delta=1e-12)
        self.assertEqual(states[0.0]["energy_J"], 0.0)
        self.assertEqual(states[0.0]["min_J"], 1.0)
        self.assertEqual(states[0.0]["max_J"], 1.0)
        self.assertEqual(diag[0.0]["newton"], 0)
        # Reversible: unloading from 1.0 to 0.5 must reproduce a direct 0.5
        # solve in displacements, stresses, reactions and stored energy.
        direct_text, _, _, _, _ = self.uniaxial_text(lam_x=1.3,
                                                     fractions=[0.5])
        direct = run(direct_text)
        self.assertEqual(direct.returncode, 0, direct.stderr)
        direct_nodes, direct_elements, direct_info = parse(direct.stdout)
        direct_state = parse_hyperelastic_states(direct.stderr)[0.5]
        direct_diag = parse_fraction_diagnostics(direct.stderr)[0.5]
        prefix_text, _, _, _, _ = self.uniaxial_text(lam_x=1.3,
                                                     fractions=[0.5, 1.0, 0.5])
        prefix = run(prefix_text)
        self.assertEqual(prefix.returncode, 0, prefix.stderr)
        p_nodes, p_elements, p_info = parse(prefix.stdout)
        for (x, y), a, b in zip(nodes, direct_nodes, p_nodes):
            self.close(a[2], b[2], 0.15, 1e-8)
            self.close(a[3], b[3], 0.05, 1e-8)
            self.close(a[4], b[4], 10.0, 1e-7)
            self.close(a[5], b[5], 10.0, 1e-7)
        for a, b in zip(direct_elements, p_elements):
            scale = max(max(abs(v) for v in a), max(abs(v) for v in b), 1.0)
            for x, y in zip(a, b):
                self.close(x, y, scale, 1e-8)
        for a, b in zip(direct_info["equilibrium"], p_info["equilibrium"]):
            self.assertAlmostEqual(a, b, delta=1e-7)
        p_state = parse_hyperelastic_states(prefix.stderr)[0.5]
        p_diag = parse_fraction_diagnostics(prefix.stderr)[0.5]
        self.close(p_state["energy_J"], direct_state["energy_J"],
                   direct_state["energy_J"], 1e-8)
        self.close(p_diag["sum_rx_N"], direct_diag["sum_rx_N"],
                   abs(direct_diag["sum_rx_N"]), 1e-8)

    def test_newton_order_and_bounded_iterations(self):
        text, _, _, _, _ = self.uniaxial_text(lam_x=1.3, fractions=[1.0])
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        diag = parse_fraction_diagnostics(result.stderr)[1.0]
        self.assertGreaterEqual(diag["newton"], 4)
        self.assertLess(diag["newton"], 50)
        residuals = [value for index, value in diag["iterations"]
                     if index >= 1 and value > 1e-15]
        orders = []
        for k in range(1, len(residuals) - 1):
            e0, e1, e2 = residuals[k - 1], residuals[k], residuals[k + 1]
            if e0 > e1 > e2 > 0.0:
                orders.append(math.log(e1 / e2) / math.log(e0 / e1))
        self.assertGreaterEqual(len(orders), 2, residuals)
        self.assertGreaterEqual(sum(1 for value in orders[:3] if value >= 1.8), 2,
                                orders)

    def test_example_cycle_runs_and_returns_to_reference(self):
        result = run((ROOT / "examples" / "hyperelastic_strip.txt").read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        out, elements, info = parse(result.stdout)
        states = parse_hyperelastic_states(result.stderr)
        self.assertEqual(set(states), {0.5, 1.0, 0.0})
        self.close(states[1.0]["energy_J"], 1.9736821493299797,
                   1.9736821493299797, 1e-8)
        self.close(states[1.0]["min_J"], 1.1051090916445774,
                   1.1051090916445774, 1e-8)
        for row in out:
            self.assertEqual(row[2], 0.0)
            self.assertEqual(row[3], 0.0)
        for row in elements:
            for value in row:
                self.assertAlmostEqual(value, 0.0, delta=1e-12)
        for value in info["equilibrium"]:
            self.assertAlmostEqual(value, 0.0, delta=1e-12)

    def test_rigid_finite_rotation_is_stress_free(self):
        # Free interior, boundary driven by repeated fractions of a 0.5 rad
        # rotation: the affine rigid rotation is the exact solution.
        nx = ny = 3
        width, height = 1.0, 0.5
        nodes, elements = grid(nx, ny, width, height)
        theta = 0.5
        c, s = math.cos(theta), math.sin(theta)
        boundary = [n for n, (x, y) in enumerate(nodes)
                    if x in (0.0, width) or y in (0.0, height)]
        fixes = {}
        for n in boundary:
            x, y = nodes[n]
            fixes[(n, 0)] = c * x - s * y - x
            fixes[(n, 1)] = s * x + c * y - y
        text = model_text(nodes, elements, fixes, {}, self.E, self.NU, self.T,
                          hyperelastic=True, fractions=[0.25, 0.5, 0.75, 1.0])
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, out_elements, info = parse(result.stdout)
        for (x, y), row in zip(nodes, out):
            want_x = c * x - s * y
            want_y = s * x + c * y
            self.close(x + row[2], want_x, 1.0, 1e-11)
            self.close(y + row[3], want_y, 1.0, 1e-11)
            self.close(row[4], 0.0, self.E * self.T, 1e-10)
            self.close(row[5], 0.0, self.E * self.T, 1e-10)
        for row in out_elements:
            for value in row:
                self.close(value, 0.0, self.E, 1e-10)
        for value in info["equilibrium"]:
            self.close(value, 0.0, self.E * self.T, 1e-10)
        state = parse_hyperelastic_states(result.stderr)[1.0]
        self.close(state["energy_J"], 0.0, self.E * self.T * width * height, 1e-9)
        for key in ("min_J", "max_J", "min_thickness", "max_thickness"):
            self.close(state[key], 1.0, 1.0, 1e-10)

        # A full 120 degree rotation prescribed on every node leaves the
        # stress, reactions and stored energy at zero as well.
        theta = 2.0 * math.pi / 3.0
        c, s = math.cos(theta), math.sin(theta)
        all_fixes = {}
        for n, (x, y) in enumerate(nodes):
            all_fixes[(n, 0)] = c * x - s * y - x
            all_fixes[(n, 1)] = s * x + c * y - y
        text = model_text(nodes, elements, all_fixes, {}, self.E, self.NU,
                          self.T, hyperelastic=True)
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, out_elements, info = parse(result.stdout)
        for row in out_elements:
            for value in row:
                self.close(value, 0.0, self.E, 1e-8)
        for value in info["equilibrium"]:
            self.close(value, 0.0, self.E * self.T, 1e-8)
        state = parse_hyperelastic_states(result.stderr)[1.0]
        self.close(state["energy_J"], 0.0, self.E * self.T * width * height, 1e-8)
        self.close(state["min_J"], 1.0, 1.0, 1e-9)
        self.close(state["max_J"], 1.0, 1.0, 1e-9)

    def test_cauchy_stress_and_reactions_consistent_for_affine_shear(self):
        # General affine deformation on the boundary of a 2x2 grid: interior
        # nodes are free. P2 is non-symmetric, Cauchy stress is symmetric, and
        # reactions must match nominal stresses reconstructed from Cauchy.
        nx = ny = 2
        width, height = 1.0, 1.0
        nodes, elements = grid(nx, ny, width, height)
        f11, f12, f21, f22 = 1.1, 0.3, 0.05, 0.95
        boundary = [n for n, (x, y) in enumerate(nodes)
                    if x in (0.0, width) or y in (0.0, height)]
        fixes = {}
        for n in boundary:
            x, y = nodes[n]
            fixes[(n, 0)] = (f11 - 1.0) * x + f12 * y
            fixes[(n, 1)] = f21 * x + (f22 - 1.0) * y
        text = model_text(nodes, elements, fixes, {}, self.E, self.NU,
                          self.T, hyperelastic=True, fractions=[0.5, 1.0])
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, out_elements, info = parse(result.stdout)
        for (x, y), row in zip(nodes, out):
            self.close(x + row[2], f11 * x + f12 * y, 1.0, 1e-9)
            self.close(y + row[3], f21 * x + f22 * y, 1.0, 1e-9)
        # Independent Cauchy stress and plane-stress thickness from F.
        mu = self.E / (2.0 * (1.0 + self.NU))
        lam = self.E * self.NU / ((1.0 + self.NU) * (1.0 - 2.0 * self.NU))
        j2 = f11 * f22 - f12 * f21
        lo, hi = 1e-8, 10.0

        def resid(t):
            return mu * t * t + lam * math.log(j2 * t) - mu

        while resid(lo) > 0.0:
            lo *= 0.1
        while resid(hi) < 0.0:
            hi *= 2.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if resid(mid) > 0.0:
                hi = mid
            else:
                lo = mid
        tz = 0.5 * (lo + hi)
        det = j2 * tz
        # Cauchy stress in plane stress from B = F2 F2^T.
        b11 = f11 * f11 + f12 * f12
        b12 = f11 * f21 + f12 * f22
        b22 = f21 * f21 + f22 * f22
        sxx = mu * (b11 - tz * tz) / det
        syy = mu * (b22 - tz * tz) / det
        sxy = mu * b12 / det
        for row in out_elements:
            self.close(row[0], sxx, abs(sxx), 1e-8)
            self.close(row[1], syy, abs(syy), 1e-8)
            self.close(row[2], sxy, abs(sxy), 1e-8)
        # Nominal stress reconstructed from printed Cauchy and F, then nodal
        # internal forces from the total-Lagrangian element gradient.
        j2 = f11 * f22 - f12 * f21
        inv_t = [f22 / j2, -f21 / j2, -f12 / j2, f11 / j2]
        # P2 = J sigma F2^{-T}, with J = det above.
        sa = [out_elements[0][0], out_elements[0][2],
              out_elements[0][2], out_elements[0][1]]
        p = [0.0] * 4
        for i in range(2):
            for col in range(2):
                value = 0.0
                for k in range(2):
                    value += det * sa[2 * i + k] * inv_t[2 * k + col]
                p[2 * i + col] = value
        self.assertGreater(abs(p[1] - p[2]), 1e-4 * max(abs(v) for v in p))
        internal = [[0.0, 0.0] for _ in nodes]
        for tri in elements:
            pts = [nodes[n] for n in tri]
            (x1, y1), (x2, y2), (x3, y3) = pts
            det2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
            area = abs(det2) / 2.0
            grad = [((y2 - y3) / det2, (x3 - x2) / det2),
                    ((y3 - y1) / det2, (x1 - x3) / det2),
                    ((y1 - y2) / det2, (x2 - x1) / det2)]
            for (gx, gy), node in zip(grad, tri):
                internal[node][0] += self.T * area * (gx * p[0] + gy * p[1])
                internal[node][1] += self.T * area * (gx * p[2] + gy * p[3])
        scale = max(abs(v) for row in internal for v in row)
        for n, row in enumerate(out):
            for axis in (0, 1):
                if (n, axis) in fixes:
                    self.close(row[4 + axis], internal[n][axis], scale, 1e-7)
                else:
                    self.close(internal[n][axis], 0.0, scale, 1e-7)
                    self.close(row[4 + axis], 0.0, scale, 1e-7)
        for value in info["equilibrium"]:
            self.close(value, 0.0, scale, 1e-7)

    def test_direct_and_threads_agree_and_rejections(self):
        text, _, _, _, _ = self.uniaxial_text(lam_x=1.3,
                                              fractions=[0.5, 1.0])
        cg = run(text)
        direct = run(text, ("--direct",))
        self.assertEqual(cg.returncode, 0, cg.stderr)
        self.assertEqual(direct.returncode, 0, direct.stderr)
        cg_nodes, cg_elements, cg_info = parse(cg.stdout)
        d_nodes, d_elements, d_info = parse(direct.stdout)
        self.assertGreater(d_info["iterations"], 0)
        for a, b in zip(cg_nodes, d_nodes):
            for x, y in zip(a[2:], b[2:]):
                self.close(x, y, max(abs(x), abs(y), 1.0), 1e-7)
        for a, b in zip(cg_elements, d_elements):
            for x, y in zip(a, b):
                self.close(x, y, max(abs(x), abs(y), 1.0), 1e-7)
        env = dict(os.environ, CATORY_THREADS="2", CATORY_PARALLEL_MIN="0")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text(text)
            threaded = subprocess.run(
                [str(BINARY), str(path)], capture_output=True, text=True,
                timeout=120, env=env)
        self.assertEqual(threaded.returncode, 0, threaded.stderr)
        self.assertEqual(threaded.stdout, cg.stdout)
        self.assertEqual(threaded.stderr, cg.stderr)

        nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        elements = [(0, 1, 2)]
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
        base = model_text(nodes, elements, fixes, {(1, 0): 1.0},
                          1000.0, 0.3, 0.1)
        good = base + "hyperelastic\nfractions 0.5 1\n"
        self.assertEqual(run(good).returncode, 0)
        bad = [
            (base + "hyperelastic\nhyperelastic\n", "given twice"),
            (base + "hyperelastic 1\n", "expected: hyperelastic"),
            (base + "hyperelastic\nplastic 100 100\n",
             "cannot be combined with 'plastic'"),
            (base + "hyperelastic\nexpansion 1e-5 300\n",
             "cannot be combined with 'expansion'"),
        ]
        for text_bad, message in bad:
            with self.subTest(message=message):
                result = run(text_bad)
                self.assertEqual((result.returncode, result.stdout), (2, ""),
                                 result.stderr)
                self.assertIn(message, result.stderr)

        # Runtime rejection: inverted and collapsed triangles have J <= 0.
        def all_fixed_text(u2x, u2y, u3x, u3y):
            return (
                "thickness 0.1\nmaterial 1000.0 0.3\nhyperelastic\n"
                "node 1 0 0\nnode 2 1 0\nnode 3 0 1\n"
                "element 1 1 2 3\n"
                "fix 1 x 0\nfix 1 y 0\n"
                f"fix 2 x {u2x!r}\nfix 2 y {u2y!r}\n"
                f"fix 3 x {u3x!r}\nfix 3 y {u3y!r}\n")
        for name, u2x, u2y, u3x, u3y in (
            ("inverted", -2.0, 0.0, 0.0, 0.0),
            ("collapsed", 0.0, 0.0, 1.0, -1.0),
        ):
            with self.subTest(name=name):
                result = run(all_fixed_text(u2x, u2y, u3x, u3y))
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("element 1", result.stderr)
                self.assertIn("non-positive determinant", result.stderr)
                self.assertIn("fraction 1.0", result.stderr)


class FrictionContact(Base):
    """Nodal unilateral Coulomb contact against a horizontal rigid plane."""
    E, NU, T = 1000.0, 0.3, 0.1
    TRI_NODES = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    TRI_ELEMENTS = [(0, 1, 2)]

    def triangle_text(self, forces, mu=0.5, gap=0.0, fractions=None,
                      frictions=None, fixes=None):
        if fixes is None:
            fixes = {(1, 0): 0.0, (1, 1): 0.0, (2, 0): 0.0, (2, 1): 0.0}
        if frictions is None:
            frictions = {0: (gap, mu)}
        return model_text(self.TRI_NODES, self.TRI_ELEMENTS, fixes, forces,
                          self.E, self.NU, self.T, fractions=fractions,
                          frictions=frictions)

    def solve_friction(self, text, options=()):
        result = run(text, options)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, elements, info = parse(result.stdout)
        diag = parse_friction_diagnostics(result.stderr)
        return out, elements, info, diag, result

    def triangle_stiffness(self):
        def force(u):
            return internal_forces(self.TRI_NODES, self.TRI_ELEMENTS, u,
                                   self.E, self.NU, self.T)
        c1 = force([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        c2 = force([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        return c1[0], c1[1], c2[0], c2[1]

    def test_diagonal_contact_reversal_and_dissipation(self):
        # The free vertex has grad N = (0,-1), so K = diag(250,500).
        # T is the force needed to hold x at its last value, projected
        # onto the current Coulomb interval.
        fractions = [0.125, 0.25, 0.5, 1, 0.75, 0.5, 0.375, 0]
        text = model_text([(0, 0), (0, 1), (1, 1)], [(0, 2, 1)],
                          {(i, j): 0 for i in (1, 2) for j in (0, 1)},
                          {(0, 0): 200, (0, 1): -400}, 1000, 0, 1,
                          fractions=fractions, frictions={0: (0.2, 0.25)})
        for options in ((), ("--direct",)):
            _, _, _, diag, _ = self.solve_friction(text, options)
            last = work = Fraction(0)
            for k, value in enumerate(fractions, 1):
                f = Fraction(value)
                n = max(Fraction(0), 400*f - 100)
                t = max(-n/4, min(n/4, 250*last - 200*f))
                x = (200*f+t)/250
                work -= t*(x-last)
                row = diag[k]["nodes"][1]
                self.assertAlmostEqual(row["normal_N"], float(n), delta=1e-10)
                self.assertAlmostEqual(row["tangential_N"], float(t), delta=1e-10)
                self.assertAlmostEqual(row["slip_M"], float(x-last) if n else 0, delta=1e-12)
                self.assertAlmostEqual(diag[k]["cumulative_dissipation_J"], float(work), delta=1e-10)
                last = x
            self.assertEqual(work, Fraction(155, 8))

    def test_stick_on_symmetric_patch(self):
        # Reflection cancels the horizontal terms in both global solves
        # and the condensed normal-to-tangential flexibility.
        nodes = [(0, 0), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        elements = [(1, 0, 3), (0, 4, 3), (0, 2, 5), (0, 5, 4)]
        for scale in (1, 2.0**-20):
            fixes = {(i, j): -0.01*scale if j else 0
                     for i in (3, 4, 5) for j in (0, 1)}
            text = model_text(nodes, elements, fixes, {}, 1000, 0.3, 1,
                              frictions={0: (0, 0.4)})
            for options in ((), ("--direct",)):
                with self.subTest(scale=scale, options=options):
                    out, _, _, diag, _ = self.solve_friction(text, options)
                    row = diag[1]["nodes"][1]
                    self.assertEqual(row["status"], "stick")
                    self.assertAlmostEqual(row["normal_N"]/scale, 2455/182, delta=1e-11)
                    self.assertLess(abs(row["tangential_N"]), 1e-12*scale)
                    self.assertLess(math.hypot(*out[0][2:4]), 1e-15*scale)
                    self.assertEqual(row["dissipation_J"], 0)
                    self.assertLessEqual(diag[1]["residual"], 1e-8)

    @staticmethod
    def symmetric_contact_patch(w, h):
        stride = 2*w + 1
        nodes = [(x, y) for y in range(h+1) for x in range(-w, w+1)]
        elements = []
        for y in range(h):
            for x in range(2*w):
                a = y*stride + x
                b, c, d = a+1, a+stride+1, a+stride
                elements.extend([(a, b, d), (b, c, d)] if x < w else
                                [(a, b, c), (a, c, d)])
        fixes = {(i, j): -0.01 if j else 0
                 for i in range(h*stride, len(nodes)) for j in (0, 1)}
        return nodes, elements, fixes

    def test_sticking_patch_unloads_and_reloads_without_drift(self):
        for w, h, mu in ((4, 1, 0.6), (1, 2, 1.5), (10, 4, 1)):
            nodes, elements, fixes = self.symmetric_contact_patch(w, h)
            for gap in (0, 0.001):
                text = model_text(nodes, elements, fixes, {}, 1000, 0.3, 1,
                                  fractions=[1, 0, 1],
                                  frictions={i: (gap, mu) for i in range(2*w+1)})
                for options in ((), ("--direct",)):
                    with self.subTest(w=w, h=h, gap=gap, options=options):
                        _, _, _, diag, _ = self.solve_friction(text, options)
                        self.assertEqual(diag[3]["cumulative_dissipation_J"], 0)
                        for i in range(1, 2*w+2):
                            first, unloaded, last = (diag[k]["nodes"][i] for k in (1, 2, 3))
                            self.assertEqual(first["status"], "stick")
                            self.assertEqual(last["status"], "stick")
                            self.assertEqual(unloaded["normal_N"], 0)
                            self.assertEqual(unloaded["tangential_N"], 0)
                            self.assertEqual(unloaded["clearance_M"], gap)
                            if gap:
                                self.assertEqual(unloaded["status"], "open")
                            for key in ("normal_N", "tangential_N"):
                                self.assertAlmostEqual(first[key], last[key], delta=1e-10)

    def test_partial_unloading_reverses_slip_or_releases_pressure(self):
        for w, gap, middle in ((2, 0, 0.01), (4, 0.005, 0.5)):
            nodes, elements, fixes = self.symmetric_contact_patch(w, 1)
            for key in fixes:
                if key[1] == 0:
                    fixes[key] = 0.002
            text = model_text(nodes, elements, fixes, {}, 1000, 0.3, 1,
                              fractions=[1, middle],
                              frictions={i: (gap, 0.1) for i in range(2*w+1)})
            for options in ((), ("--direct",)):
                with self.subTest(w=w, options=options):
                    _, _, _, diag, _ = self.solve_friction(text, options)
                    rows = diag[2]["nodes"]
                    if gap:
                        self.assertEqual(diag[2]["open"], len(rows))
                        self.assertEqual(diag[2]["cumulative_dissipation_J"],
                                         diag[1]["cumulative_dissipation_J"])
                        # A force on a prescribed dof changes only its reaction.
                        loaded = text + "\nforce 10 y -1\n"
                        _, _, _, supported, _ = self.solve_friction(loaded, options)
                        self.assertEqual(supported[2]["nodes"], rows)
                        self.assertAlmostEqual(supported[2]["sum_fy_N"], 0.5)
                        self.assertEqual(supported[2]["dissipation_J"], 0)
                    else:
                        self.assertEqual([row["status"] for row in rows.values()],
                                         ["slip_pos"]*2 + ["slip_neg"]*3)
                        for row in rows.values():
                            self.assertTrue(0.041 < row["normal_N"] < 0.120)

    def test_partial_slip_unloads_to_force_free_state(self):
        for w, h, middle in ((4, 1, 0.25), (10, 4, 0.5)):
            nodes, elements, fixes = self.symmetric_contact_patch(w, h)
            for key in fixes:
                if key[1] == 0:
                    fixes[key] = 0.002
            text = model_text(nodes, elements, fixes, {}, 1000, 0.3, 1,
                              fractions=[1, middle, 0, 1],
                              frictions={i: (0, 0.1) for i in range(2*w+1)})
            for options in ((), ("--direct",)):
                with self.subTest(w=w, options=options):
                    _, _, _, diag, _ = self.solve_friction(text, options)
                    self.assertGreater(diag[2]["slip_count"], 0)
                    self.assertGreater(diag[2]["stick"], 0)
                    self.assertEqual(diag[3]["open"], 2*w+1)
                    self.assertEqual(diag[3]["cumulative_dissipation_J"],
                                     diag[2]["cumulative_dissipation_J"])
                    for i, row in diag[3]["nodes"].items():
                        for key in ("normal_N", "tangential_N", "slip_M",
                                    "clearance_M", "dissipation_J"):
                            self.assertEqual(row[key], 0)
                        self.assertEqual(diag[4]["nodes"][i], diag[1]["nodes"][i])

    def test_symmetric_contact_with_iterative_solve_error(self):
        for w, h in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5),
                     (6, 3), (8, 2), (2, 6), (1, 8), (10, 4)):
            nodes, elements, fixes = self.symmetric_contact_patch(w, h)
            text = model_text(nodes, elements, fixes, {}, 1000, 0.3, 1,
                              frictions={w: (0, 0.4)})
            normal = None
            for options in (("--direct",), ()):
                with self.subTest(w=w, h=h, options=options):
                    out, _, _, diag, _ = self.solve_friction(text, options)
                    row = diag[1]["nodes"][w+1]
                    self.assertEqual(row["status"], "stick")
                    self.assertEqual(row["dissipation_J"], 0)
                    self.assertLess(math.hypot(*out[w][2:4]), 1e-10)
                    self.assertLess(abs(row["tangential_N"]), 1e-8)
                    self.assertLessEqual(diag[1]["residual"], 1e-8)
                    if normal is None:
                        normal = row["normal_N"]
                        self.assertGreater(normal, 0)
                    self.assertAlmostEqual(row["normal_N"]/normal, 1, delta=1e-8)
                    if (w, h) == (3, 3):
                        self.assertAlmostEqual(row["normal_N"], 6.814673047600569, delta=1e-8)

    def test_stick_with_cancelling_horizontal_flexibility(self):
        # The free x response vanishes at Fx/Fy = 5/11. Neither
        # individual contribution to the horizontal correction vanishes.
        for fx in (-5, -5.000000001, -4.999999999):
            text = model_text([(0, 0), (0, 1), (1, 0)], [(0, 2, 1)],
                              {(i, j): 0 for i in (1, 2) for j in (0, 1)},
                              {(0, 0): fx, (0, 1): -11}, 1000, 0.25, 1,
                              frictions={0: (0, 0.6)})
            for options in ((), ("--direct",)):
                with self.subTest(fx=fx, options=options):
                    out, _, _, diag, _ = self.solve_friction(text, options)
                    row = diag[1]["nodes"][1]
                    self.assertEqual(row["status"], "stick")
                    self.assertAlmostEqual(row["normal_N"], 11, delta=1e-12)
                    self.assertAlmostEqual(row["tangential_N"], -fx, delta=1e-12)
                    self.assertEqual(row["dissipation_J"], 0)
                    self.assertLess(math.hypot(*out[0][2:4]), 1e-15)
                    self.assertLessEqual(diag[1]["residual"], 1e-8)

    def test_contact_scales_are_local_to_node_and_direction(self):
        for fx, fy, far_gap in ((1, -1e-11, 0), (1e-11, -1, 0), (0, -1, 1e9)):
            nodes = [(0, 0), (0, 1), (1, 1), (2, 0), (2, 1), (3, 1)]
            text = model_text(nodes, [(0, 2, 1), (3, 5, 4)],
                              {(i, j): 0 for i in (1, 2, 4, 5) for j in (0, 1)},
                              {(0, 0): fx, (0, 1): fy}, 1000, 0, 1,
                              frictions={0: (0, 0), 3: (far_gap, 0)})
            for options in ((), ("--direct",)):
                with self.subTest(fx=fx, fy=fy, far_gap=far_gap, options=options):
                    out, _, _, diag, _ = self.solve_friction(text, options)
                    row = diag[1]["nodes"][1]
                    self.assertAlmostEqual(row["normal_N"]/(-fy), 1, delta=1e-10)
                    self.assertEqual(row["tangential_N"], 0)
                    self.assertAlmostEqual(out[0][2], fx/250, delta=abs(fx)*1e-12)
                    self.assertAlmostEqual(out[0][3], 0, delta=abs(fy)*1e-12)

    def test_analytic_stick_slip_and_mu_zero_both_solvers(self):
        kxx, kyx, kxy, kyy = self.triangle_stiffness()
        det = kxx * kyy - kxy * kyx
        for options in ((), ("--direct",)):
            with self.subTest(options=options, case="stick"):
                text = self.triangle_text({(0, 0): 5.0, (0, 1): -10.0}, mu=0.6)
                out, _, info, diag, _ = self.solve_friction(text, options)
                self.close(out[0][2], 0.0, 1e-8)
                self.close(out[0][3], 0.0, 1e-8)
                self.close(out[0][4], 0.0, 10.0)
                self.close(out[0][5], 0.0, 10.0)
                node = diag[1]["nodes"][1]
                self.assertEqual(node["status"], "stick")
                self.close(node["normal_N"], 10.0, 10.0, 1e-8)
                self.close(node["tangential_N"], -5.0, 10.0, 1e-8)
                self.assertAlmostEqual(node["slip_M"], 0.0, delta=1e-12)
                self.assertAlmostEqual(node["dissipation_J"], 0.0, delta=1e-12)
                self.assertEqual((diag[1]["active"], diag[1]["stick"],
                                  diag[1]["slip_count"], diag[1]["open"]),
                                 (1, 1, 0, 0))
                self.assertLessEqual(info["residual"], 1e-8)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 10.0, 1e-8)

            for sign in (1.0, -1.0):
                with self.subTest(options=options, sign=sign):
                    fx, fy, mu = sign * 10.0, -10.0, 0.5
                    if sign > 0.0:
                        ux = (fx + mu * fy) / (kxx + mu * kyx)
                    else:
                        ux = (fx - mu * fy) / (kxx - mu * kyx)
                    normal = kyx * ux - fy
                    tangential = -mu * normal * sign
                    text = self.triangle_text({(0, 0): fx, (0, 1): fy}, mu=mu)
                    out, _, info, diag, _ = self.solve_friction(text, options)
                    self.close(out[0][2], ux, abs(ux), 1e-8)
                    self.close(out[0][3], 0.0, abs(ux), 1e-8)
                    node = diag[1]["nodes"][1]
                    self.assertEqual(node["status"],
                                     "slip_pos" if sign > 0.0 else "slip_neg")
                    self.close(node["normal_N"], normal, abs(normal), 1e-8)
                    self.close(node["tangential_N"], tangential, abs(tangential), 1e-8)
                    self.assertGreater(node["normal_N"], 0.0)
                    self.assertLessEqual(abs(node["tangential_N"]),
                                         mu * node["normal_N"] * (1 + 1e-8) + 1e-12)
                    self.close(node["slip_M"], ux, abs(ux), 1e-8)
                    self.assertGreater(node["slip_M"] * sign, 0.0)
                    dissipation = -node["tangential_N"] * node["slip_M"]
                    self.close(node["dissipation_J"], dissipation, dissipation, 1e-8)
                    self.close(diag[1]["dissipation_J"], dissipation,
                               dissipation, 1e-8)
                    self.close(diag[1]["cumulative_dissipation_J"], dissipation,
                               dissipation, 1e-8)
                    self.assertEqual(diag[1]["slip_count"], 1)
                    self.assertAlmostEqual(node["clearance_M"], 0.0, delta=1e-10)
                    self.assertLessEqual(diag[1]["max_penetration_M"], 1e-8 * abs(ux))
                    self.close(diag[1]["max_slip_M"], abs(ux), abs(ux), 1e-8)
                    self.assertLessEqual(info["residual"], 1e-8)
                    for value in info["equilibrium"]:
                        self.close(value, 0.0, abs(fx) + abs(fy), 1e-8)

            with self.subTest(options=options, case="mu_zero"):
                fx, fy, mu = 10.0, -10.0, 0.0
                ux = fx / kxx
                normal = kyx * ux - fy
                text = self.triangle_text({(0, 0): fx, (0, 1): fy}, mu=mu)
                out, _, _, diag, _ = self.solve_friction(text, options)
                self.close(out[0][2], ux, ux, 1e-8)
                self.close(out[0][3], 0.0, ux, 1e-8)
                node = diag[1]["nodes"][1]
                self.assertAlmostEqual(node["tangential_N"], 0.0, delta=1e-10)
                self.close(node["normal_N"], normal, abs(normal), 1e-8)
                self.assertAlmostEqual(node["dissipation_J"], 0.0, delta=1e-12)
                self.assertAlmostEqual(diag[1]["cumulative_dissipation_J"], 0.0,
                                       delta=1e-12)
                self.assertEqual(node["status"], "slip_pos")
                self.assertLessEqual(abs(node["tangential_N"]),
                                     mu * node["normal_N"] + 1e-10)

    def test_opening_contact_and_reopening_with_fractions(self):
        kxx, kyx, kxy, kyy = self.triangle_stiffness()
        det = kxx * kyy - kxy * kyx
        gap, mu = 0.2, 0.5
        fx, fy = 10.0, -10.0
        fractions = [0.2, 1.0, 0.2]
        text = self.triangle_text({(0, 0): fx, (0, 1): fy}, mu=mu, gap=gap,
                                  fractions=fractions)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                out, _, info, diag, _ = self.solve_friction(text, options)
                self.assertEqual(set(diag), {1, 2, 3})
                for step, ratio in ((1, 0.2), (3, 0.2)):
                    ux = (kyy * fx * ratio - kxy * fy * ratio) / det
                    uy = (-kyx * fx * ratio + kxx * fy * ratio) / det
                    self.assertGreater(gap + uy, 0.0)
                    node = diag[step]["nodes"][1]
                    self.assertEqual(node["status"], "open")
                    self.assertAlmostEqual(node["normal_N"], 0.0, delta=1e-12)
                    self.assertAlmostEqual(node["tangential_N"], 0.0, delta=1e-12)
                    self.assertAlmostEqual(node["clearance_M"], gap + uy,
                                           delta=1e-9)
                    self.assertAlmostEqual(node["slip_M"], 0.0, delta=1e-12)
                    self.assertEqual(diag[step]["open"], 1)
                    self.assertEqual(diag[step]["active"], 0)
                    self.assertAlmostEqual(diag[step]["dissipation_J"], 0.0,
                                           delta=1e-12)
                closed = diag[2]["nodes"][1]
                self.assertIn(closed["status"], ("stick", "slip_pos"))
                self.assertGreater(closed["normal_N"], 0.0)
                self.assertAlmostEqual(closed["clearance_M"], 0.0, delta=1e-10)
                self.assertEqual(diag[2]["active"], 1)
                self.assertGreater(diag[2]["dissipation_J"], 0.0)
                self.assertGreater(diag[2]["cumulative_dissipation_J"], 0.0)
                self.assertEqual(diag[3]["cumulative_dissipation_J"],
                                 diag[2]["cumulative_dissipation_J"])
                # Step 3 was open after step 2, so the free elastic displacement
                # returns to the same base solution.
                self.close(out[0][2], (kyy * fx * 0.2 - kxy * fy * 0.2) / det,
                           abs(out[0][2]), 1e-8)
                self.close(out[0][3], (-kyx * fx * 0.2
                                       + kxx * fy * 0.2) / det,
                           abs(gap), 1e-8)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 20.0, 1e-8)

    def test_reversal_signed_slip_and_cumulative_dissipation(self):
        def force(u):
            return internal_forces(self.TRI_NODES, self.TRI_ELEMENTS, u,
                                   self.E, self.NU, self.T)
        a, b = force([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])[:2]
        gx, gy = force([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])[:2]
        mu = 0.1
        fixes = {(1, 0): -0.1, (1, 1): 0.0, (2, 0): 0.0, (2, 1): 0.0}
        text = self.triangle_text({(0, 1): -10.0}, mu=mu, gap=0.0,
                                  fractions=[1.0, 2.0, 1.0], fixes=fixes)
        expected_ux = []
        previous = 0.0
        cumulative = 0.0
        for fraction, mode in ((1.0, "neg"), (2.0, "neg"), (1.0, "pos")):
            up = -0.1 * fraction
            fy = -10.0 * fraction
            if mode == "neg":
                ux = (mu * (gy * up - fy) - gx * up) / (a - mu * b)
                normal = b * ux + gy * up - fy
                tangential = mu * normal
                expected_status = "slip_neg"
            else:
                ux = (-mu * (gy * up - fy) - gx * up) / (a + mu * b)
                normal = b * ux + gy * up - fy
                tangential = -mu * normal
                expected_status = "slip_pos"
            increment = ux - previous
            dissip = -tangential * increment
            cumulative += dissip
            expected_ux.append((ux, normal, tangential, increment, dissip,
                                expected_status, cumulative))
            previous = ux
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                out, _, info, diag, _ = self.solve_friction(text, options)
                self.assertEqual(len(diag), 3)
                for step, expected in enumerate(expected_ux, start=1):
                    ux, normal, tangential, increment, dissip, status, cum = expected
                    self.assertEqual(diag[step]["fraction"],
                                     (1.0, 2.0, 1.0)[step - 1])
                    node = diag[step]["nodes"][1]
                    self.assertEqual(node["status"], status)
                    self.close(node["normal_N"], normal, abs(normal), 1e-8)
                    self.close(node["tangential_N"], tangential,
                               abs(tangential), 1e-8)
                    self.close(node["slip_M"], increment, abs(increment), 1e-8)
                    self.assertLessEqual(node["slip_M"] * tangential, 1e-18)
                    self.assertGreaterEqual(node["dissipation_J"], 0.0)
                    self.close(node["dissipation_J"], dissip, dissip, 1e-8)
                    self.close(diag[step]["dissipation_J"], dissip, dissip, 1e-8)
                    self.close(diag[step]["cumulative_dissipation_J"], cum,
                               cum, 1e-8)
                    self.assertLessEqual(abs(node["tangential_N"]),
                                         mu * node["normal_N"] * (1 + 1e-8) + 1e-12)
                self.assertLess(diag[1]["nodes"][1]["slip_M"], 0.0)
                self.assertGreater(diag[3]["nodes"][1]["slip_M"], 0.0)
                self.assertAlmostEqual(out[0][2], expected_ux[-1][0], delta=1e-9)
                self.assertAlmostEqual(out[0][3], 0.0, delta=1e-10)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 20.0, 1e-8)

    def test_multiple_candidate_nodes_and_partial_open(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        elements = [(0, 1, 2), (0, 2, 3)]
        fixes = {(2, 0): 0.0, (2, 1): 0.0, (3, 0): 0.0, (3, 1): 0.0}
        forces = {(0, 0): 5.0, (0, 1): -10.0, (1, 0): -2.0, (1, 1): -4.0}
        for options in ((), ("--direct",)):
            with self.subTest(options=options, case="stick_and_slip"):
                text = model_text(nodes, elements, fixes, forces, self.E, self.NU,
                                  self.T, frictions={0: (0.0, 0.3),
                                                     1: (0.0, 0.3)})
                out, _, info, diag, _ = self.solve_friction(text, options)
                node1 = diag[1]["nodes"][1]
                node2 = diag[1]["nodes"][2]
                self.assertEqual(node1["status"], "slip_pos")
                self.assertEqual(node2["status"], "stick")
                self.assertGreater(node1["normal_N"], 0.0)
                self.assertGreater(node1["slip_M"], 0.0)
                self.close(node1["tangential_N"],
                           -0.3 * node1["normal_N"], 1.0, 1e-8)
                self.assertGreater(node2["normal_N"], 0.0)
                self.assertLessEqual(abs(node2["tangential_N"]),
                                     0.3 * node2["normal_N"] * (1 + 1e-8) + 1e-12)
                self.assertAlmostEqual(node2["slip_M"], 0.0, delta=1e-12)
                self.assertEqual(diag[1]["active"], 2)
                self.assertEqual(diag[1]["stick"], 1)
                self.assertEqual(diag[1]["slip_count"], 1)
                self.assertGreater(diag[1]["dissipation_J"], 0.0)
                for n in (1, 2):
                    self.assertAlmostEqual(diag[1]["nodes"][n]["clearance_M"],
                                           0.0, delta=1e-10)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 21.0, 1e-8)

            with self.subTest(options=options, case="one_open"):
                text = model_text(nodes, elements, fixes, forces, self.E, self.NU,
                                  self.T, frictions={0: (0.0, 0.3),
                                                     1: (1.0, 0.3)})
                out, _, info, diag, _ = self.solve_friction(text, options)
                closed = diag[1]["nodes"][1]
                opened = diag[1]["nodes"][2]
                self.assertEqual(opened["status"], "open")
                self.assertAlmostEqual(opened["normal_N"], 0.0, delta=1e-12)
                self.assertAlmostEqual(opened["tangential_N"], 0.0, delta=1e-12)
                self.assertGreater(opened["clearance_M"], 0.0)
                self.assertEqual(diag[1]["active"], 1)
                self.assertEqual(diag[1]["open"], 1)
                self.assertIn(closed["status"], ("stick", "slip_pos"))
                self.assertGreater(closed["normal_N"], 0.0)
                self.assertAlmostEqual(closed["clearance_M"], 0.0, delta=1e-10)
                self.assertLessEqual(abs(closed["tangential_N"]),
                                     0.3 * closed["normal_N"] * (1 + 1e-8) + 1e-12)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 21.0, 1e-8)

    def test_invalid_friction_inputs_are_refused(self):
        base = self.triangle_text({(0, 1): -1.0}, mu=0.5)
        good = run(base)
        self.assertEqual(good.returncode, 0, good.stderr)
        friction_line = "friction 1 0.0 0.5"
        self.assertIn(friction_line, base)
        cases = [
            (base.replace(friction_line,
                          friction_line + "\nfriction 1 0.1 0.2"),
             "given twice"),
            (base.replace(friction_line, "friction 1 -0.1 0.5"),
             "gap must be non-negative"),
            (base.replace(friction_line, "friction 1 0.0 -0.5"),
             "mu must be non-negative"),
            (base.replace(friction_line, "friction 1 0 0.5 0.1"),
             "expected: friction NODE GAP_M MU"),
            (base.replace(friction_line, "friction x 0 0.5"),
             "not a positive integer"),
            (base.replace(friction_line, "friction 9 0 0.5"),
             "node 9 does not exist"),
            (base.replace(friction_line, "friction 1 nan 0.5"),
             "not finite"),
            (base + "hyperelastic\n",
             "cannot be combined with 'hyperelastic'"),
            (base + "plastic 100 10\n",
             "cannot be combined with 'plastic'"),
            (base + "expansion 1e-5 0\n"
                   "temperature 1 0\ntemperature 2 0\ntemperature 3 0\n",
             "cannot be combined with 'expansion'"),
        ]
        fixed_text = model_text(
            self.TRI_NODES, self.TRI_ELEMENTS,
            {(0, 0): 0.0, (1, 0): 0.0, (1, 1): 0.0, (2, 0): 0.0, (2, 1): 0.0},
            {(0, 1): -1.0}, self.E, self.NU, self.T,
            frictions={0: (0.0, 0.5)})
        cases.append((fixed_text, "friction node 1 cannot have a 'fix'"))
        many = self.triangle_text({(0, 1): -1.0}, mu=0.5, frictions={})
        many = many.replace("friction 1 0.0 0.5\n", "")
        many += "".join(f"friction {i} 0 0.5\n" for i in range(1, 130))
        cases.append((many, "more than 128 friction nodes"))
        for text, message in cases:
            with self.subTest(message=message):
                result = run(text)
                self.assertEqual((result.returncode, result.stdout), (2, ""),
                                 result.stderr)
                self.assertIn(message, result.stderr)

    def test_friction_example_reversal_runs(self):
        result = run((ROOT / "examples" / "friction_slide.txt").read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        out, _, info, diag, _ = self.solve_friction(
            (ROOT / "examples" / "friction_slide.txt").read_text())
        self.assertEqual(len(diag), 3)
        self.assertLess(diag[1]["nodes"][1]["slip_M"], 0.0)
        self.assertGreater(diag[3]["nodes"][1]["slip_M"], 0.0)
        self.assertGreaterEqual(diag[3]["cumulative_dissipation_J"],
                                diag[1]["cumulative_dissipation_J"])
        self.assertAlmostEqual(out[0][2], -0.08565371024734984, delta=1e-8)
        for value in info["equilibrium"]:
            self.close(value, 0.0, 20.0, 1e-8)


def holed_panel(n, radius=0.07, side=0.45, length=0.8):
    """Quarter of a `2 side` by `2 length` plate with a central hole: `n` cells
    around the arc and from the hole to the square of side `side`, finer at the
    hole, then a structured strip up to `length`."""
    nodes, elements = [], []
    for i in range(n + 1):
        angle = i * math.pi / (2 * n)
        inner = (0.0 if i == n else radius * math.cos(angle),
                 0.0 if i == 0 else radius * math.sin(angle))
        outer = ((side, 2 * side * i / n) if 2 * i <= n
                 else (0.0 if i == n else 2 * side * (1 - i / n), side))
        for j in range(n + 1):
            s = math.expm1(2 * j / n) / math.expm1(2)
            nodes.append(outer if j == n else
                         tuple(p + s * (q - p) for p, q in zip(inner, outer)))
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            b, c, d = a + 1, a + n + 2, a + n + 1
            elements += ([(a, b, c), (a, c, d)] if (i + j) % 2 == 0
                         else [(a, b, d), (b, c, d)])
    columns, rows = n // 2, round(n / 2 * (length - side) / side)
    below = [(n - c) * (n + 1) + n for c in range(columns + 1)]
    for j in range(1, rows + 1):
        y = length if j == rows else side + (length - side) * j / rows
        above = list(range(len(nodes), len(nodes) + columns + 1))
        nodes += [(nodes[k][0], y) for k in below]
        for i in range(columns):
            a, b, c, d = below[i], below[i + 1], above[i + 1], above[i]
            elements += ([(a, b, c), (a, c, d)] if (i + j) % 2
                         else [(a, b, d), (b, c, d)])
        below = above
    return nodes, elements


class FineMeshResolution(Base):
    """Equilibria finer than binary64 displacements can resolve to the primary
    Newton floor: the residual left is the storage rounding of `u`."""

    def pulled(self, nodes, elements, sigma, t):
        """Symmetry on x = 0 and y = 0, uniform traction `sigma` on the top."""
        height = max(y for _, y in nodes)
        fixes = {(n, 0): 0.0 for n, (x, _) in enumerate(nodes) if x == 0.0}
        fixes.update({(n, 1): 0.0 for n, (_, y) in enumerate(nodes) if y == 0.0})
        top = sorted((x, n) for n, (x, y) in enumerate(nodes) if y == height)
        forces = {(n, 1): 0.0 for _, n in top}
        for (x0, a), (x1, b) in zip(top, top[1:]):
            forces[(a, 1)] += 0.5 * sigma * t * (x1 - x0)
            forces[(b, 1)] += 0.5 * sigma * t * (x1 - x0)
        return fixes, forces

    def test_elastic_fine_hole_through_newton_matches_the_linear_solve(self):
        nodes, elements = holed_panel(64)
        sigma, t = 60e6, 0.004
        fixes, forces = self.pulled(nodes, elements, sigma, t)
        linear, linear_elements, _ = self.solve(nodes, elements, fixes, forces,
                                                205e9, 0.29, t)
        size = max(abs(row[3]) for row in linear)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(model_text(nodes, elements, fixes, forces, 205e9, 0.29, t,
                                        plastic=(1e12, 1e9)), options)
                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                out, out_elements, _ = parse(result.stdout)
                for got, want in zip(out, linear):
                    self.close(got[2], want[2], size, 1e-9)
                    self.close(got[3], want[3], size, 1e-9)
                # Finite-width stress concentration, Heywood: net section
                # 2 + (1 - d/W)^3; here within 2 percent of the peak element.
                ratio = 0.07 / 0.45
                gross = (2 + (1 - ratio) ** 3) / (1 - ratio)
                peak = max(row[1] for row in out_elements)
                self.close(peak / sigma, gross, gross, 0.02)

    def test_strip_unloads_in_fine_steps_to_the_closed_form_plastic_strain(self):
        # The unloaded strip is stress free but stretched by the plastic strain,
        # so every free equation, loaded ones included, sits at the resolution
        # of a displacement far larger than the remaining strain increments.
        nodes, elements = grid(8, 24, 0.3, 0.9)
        sigma, t, sy, h = 300e6, 0.002, 250e6, 1.5e9
        fixes, forces = self.pulled(nodes, elements, sigma, t)
        fractions = [0.5, 1.0] + [1 - k / 40 for k in range(1, 41)]
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(model_text(nodes, elements, fixes, forces, 200e9, 0.3, t,
                                        plastic=(sy, h), fractions=fractions), options)
                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                out, out_elements, _ = parse(result.stdout)
                plastic = (sigma - sy) / h
                for (x, y), row in zip(nodes, out):
                    self.close(row[2], -0.5 * plastic * x, plastic * 0.9, 1e-9)
                    self.close(row[3], plastic * y, plastic * 0.9, 1e-9)
                for row in out_elements:
                    for value in row[:3]:
                        self.close(value, 0.0, sigma, 1e-9)

    def test_a_load_below_the_resolution_of_the_displacements_is_refused(self):
        # Storage rounding explains these residuals, but they are 82 and 73
        # percent of the nodal loads: a tiny load on a body shifted by one, and
        # the end of an unloading after yielding.
        nodes = [(0, 0), (1, 0), (0, 1), (-1, 0)]
        elements = [(0, 1, 2), (0, 2, 3)]
        for young, nu, sy, h, shift, load, last in (
                (2.0, 0.0, 100.0, 0.0, 1.0625, 1.2212453270876723e-16, 1 - 2 ** -50),
                (200e9, 0.3, 250e6, 100e6, 0.0, 150e6, 4.7e-14)):
            fixes = {(0, 0): shift, (2, 0): shift, (0, 1): 0.0, (1, 1): 0.0, (3, 1): 0.0}
            if shift:
                fixes[(2, 1)] = 0.0
            text = model_text(nodes, elements, fixes, {(1, 0): load, (3, 0): -load},
                              young, nu, 1.0, plastic=(sy, h), fractions=[1.0, last])
            for options in ((), ("--direct",)):
                with self.subTest(young=young, options=options):
                    result = run(text, options)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("line search", result.stderr)

    def test_a_free_node_cannot_keep_a_residual_comparable_to_the_loads(self):
        # The loaded nodes balance exactly, but the shift by 1.0625 hides the
        # answer of the unloaded nodes: they would keep half of the load.
        nodes = [(i, j) for j in range(2) for i in range(6)]
        elements = [t for i in range(5) for t in ((i, i + 1, i + 7), (i, i + 7, i + 6))]
        load = 2 ** -51
        forces = {(n, 0): load if n % 6 == 1 else -load for n in (1, 4, 7, 10)}
        for shift in (1.0625, 0.0):
            fixes = {(n, 1): 0.0 for n in range(12)}
            fixes.update({(n, 0): shift for n in (0, 5, 6, 11)})
            text = model_text(nodes, elements, fixes, forces, 2.0, 0.0, 1.0,
                              plastic=(100.0, 0.0))
            for options in ((), ("--direct",)):
                with self.subTest(shift=shift, options=options):
                    result = run(text, options)
                    if shift:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("line search", result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr[-400:])

    def test_a_large_load_elsewhere_does_not_excuse_a_weak_response(self):
        # The same strip with a triangle attached to one node and pulled along
        # y: it adds no axial force. Five equal bars between fixed ends give a
        # central stress of -4/5 of the nodal load.
        nodes = [(i, j) for j in range(2) for i in range(6)] + [(2, 2), (3, 2)]
        elements = [t for i in range(5) for t in ((i, i + 1, i + 7), (i, i + 7, i + 6))]
        elements.append((8, 13, 12))
        load = 2 ** -51
        forces = {(n, 0): load if n % 6 == 1 else -load for n in (1, 4, 7, 10)}
        forces[(12, 1)] = 2 ** -20
        for shift in (1.0625, 0.0):
            fixes = {(n, 1): 0.0 for n in (*range(12), 13)}
            fixes.update({(n, 0): shift for n in (0, 5, 6, 11)})
            text = model_text(nodes, elements, fixes, forces, 2.0, 0.0, 1.0,
                              plastic=(100.0, 0.0))
            for options in ((), ("--direct",)):
                with self.subTest(shift=shift, options=options):
                    result = run(text, options)
                    if shift:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("line search", result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr[-400:])
                        for row in parse(result.stdout)[1][4:6]:
                            self.close(row[0], -0.8 * load, load, 1e-9)

    def test_an_earlier_fraction_does_not_excuse_a_small_nonzero_target(self):
        # At 1e-10 the stored displacements leave stresses wrong by up to 37
        # percent; the large forces of the first fraction must not hide it.
        nodes = [(i, j) for j in range(2) for i in range(6)]
        elements = [t for i in range(5) for t in ((i, i + 1, i + 7), (i, i + 7, i + 6))]
        fixes = {(n, 1): 0.0 for n in range(12)}
        fixes.update({(n, 0): 1.0625 + (n % 6) * 2 ** -52 for n in (0, 5, 6, 11)})
        for fractions in ([1e-10], [1.0, 1e-10]):
            text = model_text(nodes, elements, fixes, {}, 2.0, 0.0, 1.0,
                              plastic=(100.0, 0.0), fractions=fractions)
            for options in ((), ("--direct",)):
                with self.subTest(fractions=fractions, options=options):
                    result = run(text, options)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("fraction 1e-10", result.stderr)


class TranslatedSupports(Base):
    """Supports that all share a translation strain nothing: the stresses of
    the linear solve must be those of the same model left in place."""

    def twins(self, shift, nodes, elements, fixes, forces, e, nu, t, options,
              axis=0, **kwargs):
        """Solves in place, then with every support along `axis` moved."""
        moved = {key: v + shift if key[1] == axis else v for key, v in fixes.items()}
        outputs = []
        for supports in (fixes, moved):
            result = run(model_text(nodes, elements, supports, forces, e, nu, t, **kwargs), options)
            self.assertEqual(result.returncode, 0, result.stderr[-400:])
            outputs.append(parse(result.stdout)[:2])
        return outputs

    def strip(self, extra_nodes=(), extra_elements=()):
        """Five equal bars between fixed ends under self-balanced loads of
        2^-51: the central stress is -4/5 of one load."""
        nodes = [(i, j) for j in range(2) for i in range(6)] + list(extra_nodes)
        elements = [t for i in range(5) for t in ((i, i + 1, i + 7), (i, i + 7, i + 6))]
        elements += extra_elements
        fixes = {(n, 1): 0.0 for n in range(12)}
        fixes.update({(n, 0): 0.0 for n in (0, 5, 6, 11)})
        load = 2 ** -51
        forces = {(n, 0): load if n % 6 == 1 else -load for n in (1, 4, 7, 10)}
        return nodes, elements, fixes, forces, load

    def test_tiny_loads_on_a_body_shifted_far(self):
        alone = self.strip()
        # A triangle pulled along y adds no axial force but a much larger load.
        attached = self.strip([(2, 2), (3, 2)], [(8, 13, 12)])
        attached[2][(13, 1)] = 0.0
        attached[3][(12, 1)] = 2 ** -20
        # Such a triangle on each of the four loaded nodes, each free along x.
        hung = self.strip([(1, -1), (2, -1), (4, -1), (5, -1),
                           (1, 2), (2, 2), (4, 2), (5, 2)],
                          [(1, 12, 13), (4, 14, 15), (7, 17, 16), (10, 19, 18)])
        for tip, other, sense in ((12, 13, -1), (14, 15, -1), (16, 17, 1), (18, 19, 1)):
            hung[2][(other, 1)] = 0.0
            hung[3][(tip, 1)] = sense * 2 ** -20
        for name, (nodes, elements, fixes, forces, load) in (
                ("alone", alone), ("attached", attached), ("hung", hung)):
            for options in ((), ("--direct",)):
                with self.subTest(model=name, options=options):
                    (_, in_place), (out, moved) = self.twins(
                        1.0625, nodes, elements, fixes, forces, 2.0, 0.0, 1.0, options)
                    # In place too, the large pulls set the target of the
                    # conjugate gradient, which leaves the strip 1 percent.
                    tolerance = 1e-2 if name == "hung" and not options else 1e-6
                    for rows in (in_place, moved):
                        for row in rows[4:6]:
                            self.close(row[0], -0.8 * load, load, tolerance)
                    self.assertEqual(moved[:10], in_place[:10])
                    for row in out[:12]:
                        # The nearest value f64 can print beside the shift.
                        self.close(row[2], 1.0625, math.ulp(1.0625), 1.0)

    def test_a_strain_below_the_resolution_of_the_translation(self):
        # Both supports at x = 1, and a load of 2^-58 on the third corner of
        # the unit triangle: its stiffness along x is 1, so sxx = E F.
        load = 2.0 ** -58
        fixes = {(0, 0): 1.0, (2, 0): 1.0, (0, 1): 0.0, (1, 1): 0.0, (2, 1): 0.0}
        text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], fixes,
                          {(1, 0): load}, 2.0, 0.0, 1.0)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                nodes, elements, _ = parse(result.stdout)
                self.assertEqual(elements[0], [2 * load, 0.0, 0.0, 2 * load])
                self.assertEqual([row[2] for row in nodes], [1.0, 1.0, 1.0])

    def test_a_part_that_shares_only_a_support_with_a_stretched_one(self):
        # Two unit triangles joined at a support, E = 2, nu = 0. The first has
        # its supports at x = 1 and a load of 2^-58, so sxx = 2 F. The second
        # is stretched from x = 3 to that support, so sxx = -4.
        load = 2.0 ** -58
        fixes = {(0, 0): 1.0, (2, 0): 1.0, (3, 0): 3.0, (4, 0): 1.0}
        fixes.update({(n, 1): 0.0 for n in range(5)})
        text = model_text([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)], [(0, 1, 2), (0, 3, 4)],
                          fixes, {(1, 0): load}, 2.0, 0.0, 1.0)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                self.assertEqual(parse(result.stdout)[1],
                                 [[2 * load, 0.0, 0.0, 2 * load], [-4.0, 0.0, 0.0, 4.0]])

    def test_supports_an_ulp_apart_stay_apart(self):
        # Two triangles of a unit square, E = 2, nu = 0, every dof prescribed.
        # The first has ux = (1.5, 1.5 + 2^-52, 1.5) / 1024: sxx = 2^-61.
        # Subtracting the smallest support as it is would round that away.
        ux = [v / 1024 for v in (1.5, 1.5000000000000002, 1.5, 0.1250000000000001)]
        fixes = {(n, 0): v for n, v in enumerate(ux)}
        fixes.update({(n, 1): 0.0 for n in range(4)})
        text = model_text([(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 1, 2), (1, 3, 2)],
                          fixes, {}, 2.0, 0.0, 1.0)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                nodes, elements, _ = parse(result.stdout)
                self.assertEqual([row[2] for row in nodes], ux)
                self.assertEqual(elements[0], [2.0 ** -61, 0.0, 0.0, 2.0 ** -61])
                sxx, sxy = 2 * (ux[3] - ux[2]), ux[3] - ux[1]
                for got, want in zip(elements[1], (sxx, 0.0, sxy, math.hypot(sxx, math.sqrt(3) * sxy))):
                    self.close(got, want, abs(sxx), 1e-12)

    def out_of_range(self):
        """Supports at x = 1.2e308 and a load that sends the third corner of
        the unit triangle to -1.2e308: the displacement relative to the
        supports leaves the f64 range, the displacement does not."""
        fixes = {(0, 0): 1.2e308, (2, 0): 1.2e308, (0, 1): 0.0, (1, 1): 0.0, (2, 1): 0.0}
        return fixes, {(1, 0): -1.5e307}

    def assert_refused(self, text, options, message):
        result = run(text, options)
        self.assertEqual((result.returncode, result.stdout), (1, ""), result.stderr[-400:])
        self.assertIn(message, result.stderr)

    def test_a_relative_displacement_out_of_range_is_refused(self):
        # As given, the translation would hide every weaker response.
        text = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], *self.out_of_range(),
                          0.03125, 0.0, 4.0)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                self.assert_refused(text, options, "values leave the f64 range")

    def test_a_body_out_of_range_does_not_hide_the_stress_of_another(self):
        # Alone, the second triangle has sxx = 2^949. Solving both as given
        # rounded its free displacement to its translation, a zero stress.
        triangle = [(0, 0), (1, 0), (0, 1)]
        shift = 1.0625 * 2.0 ** 1023
        fixes = {(0, 0): shift, (2, 0): shift, (0, 1): 0.0, (1, 1): 0.0, (2, 1): 0.0}
        forces = {(1, 0): 2.0 ** 950}
        alone = model_text(triangle, [(0, 1, 2)], fixes, forces, 0.03125, 0.0, 4.0)
        first_fixes, first_forces = self.out_of_range()
        first_fixes.update({(n + 3, axis): v for (n, axis), v in fixes.items()})
        first_forces.update({(n + 3, axis): v for (n, axis), v in forces.items()})
        both = model_text(triangle + [(x + 3, y) for x, y in triangle],
                          [(0, 1, 2), (3, 4, 5)], first_fixes, first_forces,
                          0.03125, 0.0, 4.0)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(alone, options)
                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                self.assertEqual(parse(result.stdout)[1],
                                 [[2.0 ** 949, 0.0, 0.0, 2.0 ** 949]])
                self.assert_refused(both, options, "values leave the f64 range")

    def test_an_underflow_in_place_is_not_hidden_by_the_translation(self):
        # A unit triangle sets the scale of the solve. The other, of stiffness
        # 2^-930, is sheared by an ulp of 1 and pulled so that sxx = 2^-983: a
        # displacement of 2^-54, below half that ulp. A support at uy = 2^-100
        # makes one stiffness product underflow.
        triangle = [(0, 0), (1, 0), (0, 1)]
        nodes = triangle + [(x + 3, y) for x, y in triangle]
        soft, ulp = 2.0 ** -930, 2.0 ** -52
        stress = 2.0 ** -983
        for shift in (0.0, 1.0):
            for tiny in (2.0 ** -100, 0.0):
                fixes = {(n, axis): 0.0 for n in (0, 2) for axis in (0, 1)}
                fixes.update({(1, 1): 0.0, (3, 0): shift, (5, 0): shift + ulp,
                              (3, 1): 0.0, (4, 1): tiny, (5, 1): 0.0})
                text = model_text(nodes, [(0, 1, 2), (3, 4, 5)], fixes,
                                  {(1, 0): 1.0, (4, 0): soft * 2.0 ** -54},
                                  1.0, 0.0, 1.0, materials={1: (soft, 0.0)})
                for options in ((), ("--direct",)):
                    with self.subTest(shift=shift, tiny=tiny, options=options):
                        if tiny:
                            self.assert_refused(text, options, "underflows f64")
                            continue
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr[-400:])
                        for got, want in zip(parse(result.stdout)[1][1], (stress, 0.0, stress)):
                            self.close(got, want, stress, 1e-12)

    def test_a_pure_translation_has_no_stress_at_all(self):
        nodes, elements = grid(2, 1, 2.0, 1.0)
        fixes = {(n, 0): 1e6 for n in (0, 2, 3, 5)}
        fixes.update({(n, 1): 0.0 for n in range(6)})
        for ys in (range(6), (0, 2, 3, 5)):
            held = {k: v for k, v in fixes.items() if k[1] == 0 or k[0] in ys}
            text = model_text(nodes, elements, held, {}, 2e11, 0.3, 1.0)
            for options in ((), ("--direct",)):
                with self.subTest(ys=tuple(ys), options=options):
                    result = run(text, options)
                    self.assertEqual(result.returncode, 0, result.stderr[-400:])
                    out, rows, _ = parse(result.stdout)
                    self.assertEqual(rows, [[0.0] * 4] * 4)
                    self.assertEqual([row[2:] for row in out], [[1e6, 0.0, 0.0, 0.0]] * 6)

    def plate(self, n, sigma=60e6, t=0.004):
        nodes, elements = holed_panel(n)
        fixes, forces = FineMeshResolution.pulled(self, nodes, elements, sigma, t)
        return nodes, elements, fixes, forces, 205e9, 0.29, t

    def assert_same(self, in_place, moved, shift, axis=0, tolerance=1e-9):
        stress = max(abs(v) for row in in_place[1] for v in row)
        for want, got in zip(in_place[1], moved[1]):
            for a, b in zip(want, got):
                self.close(b, a, stress, tolerance)
        size = max(abs(row[2 + axis]) for row in in_place[0])
        for want, got in zip(in_place[0], moved[0]):
            self.close(got[2 + axis] - shift, want[2 + axis],
                       size + math.ulp(shift) / tolerance, tolerance)

    def test_ordinary_loads_on_a_body_translated_far(self):
        # A conjugate gradient stopped on the right-hand side of the moved
        # model leaves 1e-4 at 1 m and 10 percent at 1000 m.
        for shift in (1.0, 1000.0):
            for options in ((), ("--direct",)):
                with self.subTest(shift=shift, options=options):
                    self.assert_same(*self.twins(shift, *self.plate(32), options), shift)

    def test_fine_holed_panel_translated(self):
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                self.assert_same(*self.twins(1.0, *self.plate(128), options), 1.0)

    def test_small_stretch_of_a_body_translated_far(self):
        # Uniaxial stress E * d / L with no load: only the difference of the
        # two support values drives it.
        nodes, elements = grid(8, 2, 4.0, 1.0)
        stretch = 2 ** -30
        fixes = {(n, 0): 0.0 for n, (x, _) in enumerate(nodes) if x == 0.0}
        fixes.update({(n, 0): stretch for n, (x, _) in enumerate(nodes) if x == 4.0})
        fixes[(0, 1)] = 0.0
        for plane_strain in (False, True):
            for options in ((), ("--direct",)):
                with self.subTest(plane_strain=plane_strain, options=options):
                    outputs = []
                    for shift in (0.0, 2.0 ** 20):
                        moved = {k: v + shift if k[1] == 0 else v for k, v in fixes.items()}
                        text = model_text(nodes, elements, moved, {}, 200e9, 0.25, 0.01)
                        if plane_strain:
                            text = "plane_strain\n" + text
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr[-400:])
                        rows = [line.split() for line in result.stdout.splitlines()
                                if line.startswith("element ")]
                        outputs.append([float(row[2]) for row in rows])
                    want = 200e9 * stretch / 4.0 / ((1 - 0.25 ** 2) if plane_strain else 1.0)
                    for got in outputs[1]:
                        self.close(got, want, want, 1e-9)

    def test_thermal_strain_on_a_body_translated_far(self):
        nodes, elements = grid(6, 3, 2.0, 1.0, distort=0.2)
        held = {(n, a): 0.0 for n, (x, _) in enumerate(nodes) if x == 0.0 for a in (0, 1)}
        temperatures = [20.0 + 40.0 * x + 10.0 * y for x, y in nodes]
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                self.assert_same(*self.twins(
                    1000.0, nodes, elements, held, {}, 70e9, 0.3, 0.01, options,
                    expansion=(23e-6, 20.0), temperatures=temperatures), 1000.0,
                    tolerance=REL)

    def test_load_fractions_on_a_body_translated_far(self):
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                nodes, elements, fixes, forces, load = self.strip()
                (_, in_place), (_, moved) = self.twins(
                    1.0625, nodes, elements, fixes, forces, 2.0, 0.0, 1.0,
                    options, fractions=[0.5, 1.0])
                self.assertEqual(moved, in_place)
                for row in moved[4:6]:
                    self.close(row[0], -0.8 * load, load, 1e-6)

    def test_axisymmetric_body_translated_along_its_axis(self):
        # Only z is a rigid motion of a solid of revolution.
        nodes = [(r, z) for z in range(6) for r in (1.0, 2.0)]
        elements = [t for j in range(5) for t in ((2 * j, 2 * j + 1, 2 * j + 3),
                                                  (2 * j, 2 * j + 3, 2 * j + 2))]
        fixes = {(n, 1): 0.0 for n in (0, 1, 10, 11)}
        load = 2 ** -51
        forces = {(n, 1): load if n < 4 else -load for n in (2, 3, 8, 9)}
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                outputs = []
                for shift in (0.0, 1.0625):
                    text = model_text(nodes, elements, {k: shift for k in fixes}, forces, 2.0, 0.0, 1.0)
                    result = run(text.replace("thickness 1.0\n", "axisymmetric\n"), options)
                    self.assertEqual(result.returncode, 0, result.stderr[-400:])
                    outputs.append([line for line in result.stdout.splitlines()
                                    if line.startswith("element ")])
                self.assertEqual(outputs[1], outputs[0])
                self.assertTrue(any(float(line.split()[3]) != 0.0 for line in outputs[0]))

    def test_load_fractions_scale_the_supports_after_the_translation(self):
        # Supports q + t, every sum exact, q unequal: at any fraction the
        # element lines and the residuals must be those of the supports q.
        # Scaling q + t first would round q away. The resultants sum over the
        # non-zero supports, which the translation changes by definition.
        nodes, elements = grid(3, 2, 3.0, 2.0, distort=0.2)
        nodes = [(x + 1.0, y) for x, y in nodes]
        held = {0: (0, 4, 8, 3), 1: (0, 1, 2, 3, 11)}
        e = 2.0 ** 36
        for shift, unit in ((1.5000000000000004, 2.0 ** -52), (1000.0, 2.0 ** -20),
                            (-1000.0, 2.0 ** -20)):
            step = math.copysign(unit, shift)
            supports = {(n, a): step * (0, 1, 3, 2, 1)[i]
                        for a, ids in held.items() for i, n in enumerate(ids)}
            forces = {(5, 0): e * unit / 4, (6, 1): -e * unit / 8, (10, 1): e * unit / 2}
            for kind, thermal in (("plane", False), ("plane", True), ("plane_strain", True),
                                  ("axisymmetric", False)):
                axes = (1,) if kind == "axisymmetric" else (0, 1)
                moved = {k: v + shift if k[1] in axes else v for k, v in supports.items()}
                for fractions in ((0.3,), (0.75,), (1.0, 0.3), (0.3, 0.75, 0.0)):
                    for options in ((), ("--direct",)):
                        with self.subTest(shift=shift, kind=kind, thermal=thermal,
                                          fractions=fractions, options=options):
                            outputs = []
                            for fixes in (supports, moved):
                                text = model_text(
                                    nodes, elements, fixes, forces, e, 0.25, 1.0,
                                    expansion=(unit, 0.0) if thermal else None,
                                    temperatures=[x for x, _ in nodes] if thermal else None,
                                    fractions=fractions)
                                if kind == "plane_strain":
                                    text = "plane_strain\n" + text
                                if kind == "axisymmetric":
                                    text = text.replace("thickness 1.0\n", "axisymmetric\n")
                                result = run(text, options)
                                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                                outputs.append(
                                    [line for line in result.stdout.splitlines()
                                     if line.startswith("element ")]
                                    + [line.split(" sum_rx_N")[0]
                                       for line in result.stderr.splitlines()
                                       if line.startswith("# fraction")])
                            self.assertEqual(outputs[1], outputs[0])
                            if fractions[-1]:
                                self.assertNotEqual(float(outputs[0][0].split()[2]), 0.0)


def patch_linear_field():
    """The patch test of the golden file: a general linear field prescribed on
    the boundary of a distorted mesh. Returns the mesh, ux and uy as
    coefficients of (1, x, y), the supports and (E, nu, t)."""
    nodes, elements = grid(4, 3, 2.0, 1.0, distort=0.25)
    field = (1e-4, 2e-3, 5e-4), (-3e-4, -7e-4, 1e-3)
    width = max(x for x, _ in nodes)
    height = max(y for _, y in nodes)
    fixes = {(n, a): c0 + cx * x + cy * y
             for n, (x, y) in enumerate(nodes)
             if x in (0.0, width) or y in (0.0, height)
             for a, (c0, cx, cy) in enumerate(field)}
    return nodes, elements, field, fixes, (70e9, 0.33, 0.002)


class ByteIdentity(unittest.TestCase):
    """Linear models must keep the exact stdout bytes recorded from the
    21916da solver, the last purely linear public engine. The golden files
    live in golden/ next to this file and were recorded from a build of
    git archive 21916da; they contain no path, no timing and no thread
    count, so the comparison is deterministic and needs no git history.

    patch_linear_field.stdout alone was re-recorded: all its ux supports are
    positive, so the solver now removes the value nearest zero before the
    solve, which moves the last digits. Its 21916da content is kept as
    patch_linear_field.21916da.stdout, and both are held to the exact field."""

    GOLDEN = ROOT / "tests" / "golden"

    def test_linear_models_match_recorded_golden_outputs(self):
        models = []
        models.append(("cantilever_example",
                       (ROOT / "examples" / "cantilever.txt").read_text(), ()))
        # Patch test general linear field.
        nodes, elements, _, fixes, material = patch_linear_field()
        models.append(("patch_linear_field",
                       model_text(nodes, elements, fixes, {}, *material), ()))
        # Uniaxial traction with distorted mesh.
        nodes, elements = grid(6, 3, 2.0, 0.5, distort=0.2)
        left = [j * 7 for j in range(4)]
        right = [j * 7 + 6 for j in range(4)]
        fixes = {(n, 0): 0.0 for n in left}
        fixes[(left[0], 1)] = 0.0
        sigma, t = 100e6, 0.01
        segment = sigma * t * 0.5 / 3
        forces = {(n, 0): segment * (0.5 if n in (right[0], right[-1]) else 1.0)
                  for n in right}
        models.append(("uniaxial_traction",
                       model_text(nodes, elements, fixes, forces, 210e9, 0.3, t), ()))
        # Two materials in series.
        nx, ny = 8, 2
        nodes, elements = grid(nx, ny, 2.0, 1.0)
        props = [(210e9, 0.3), (70e9, 0.2)]
        materials = {}
        for i, tri in enumerate(elements):
            center = sum(nodes[n][0] for n in tri) / 3.0
            materials[i] = props[0] if center < 1.0 else props[1]
        fixes = {(n, 1): 0.0 for n in range(len(nodes))}
        for j in range(ny + 1):
            fixes[(j * (nx + 1), 0)] = 0.0
        forces = {}
        seg = 50e6 * 0.01 * 1.0 / ny
        for j in range(ny + 1):
            node = j * (nx + 1) + nx
            forces[(node, 0)] = seg * (0.5 if j in (0, ny) else 1.0)
        models.append(("two_materials",
                       model_text(nodes, elements, fixes, forces, 1.0, 0.4, 0.01,
                                  materials=materials), ()))
        # Free thermal expansion and constrained thermal with per-element alpha.
        nodes, elements = grid(4, 3, 2.0, 1.0, distort=0.2)
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (4, 1): 0.0}
        temps = [300.0 + 20.0 * x for x, _ in nodes]
        models.append(("free_thermal",
                       model_text(nodes, elements, fixes, {}, 210e9, 0.3, 0.01,
                                  expansion=(2.3e-5, 300.0), temperatures=temps), ()))
        square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        two = [(0, 1, 2), (0, 2, 3)]
        all_fixed = {(n, a): 0.0 for n in range(4) for a in (0, 1)}
        models.append(("thermal_local_materials",
                       model_text(square, two, all_fixed, {}, 1.0, 0.4, 0.01,
                                  expansion=(1e-5, 10.0),
                                  temperatures=[11.0, 14.0, 17.0, 20.0],
                                  materials={0: (210e9, 0.3), 1: (70e9, 0.2)},
                                  alphas={0: 1.2e-5, 1: 2.4e-5}), ("--direct",)))
        for name, text, options in models:
            with self.subTest(model=name):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                expected = (self.GOLDEN / f"{name}.stdout").read_bytes()
                self.assertEqual(result.stdout.encode(), expected)

    def test_both_patch_records_agree_with_the_exact_field(self):
        """The bound, in exact arithmetic. A solve at rounding level leaves
        equation i a residual of at most gamma sum_k |K_ik| S_k, where S_k is
        the sum of the absolute terms of the field at dof k and gamma = m eps
        for the m terms of the longest row (twice the inner product bound
        m eps / 2, the other half for assembly). S also covers the rounding of
        the prescribed values. So a free dof errs by at most
        |K_ff^-1| gamma |K| S and a prescribed one by gamma S; stresses and
        reactions are sums over those displacements."""
        nodes, elements, field, fixes, material = patch_linear_field()
        e, nu, t = map(Fraction, material)
        dofs = range(2 * len(nodes))
        exact, terms = [], []
        for x, y in nodes:
            for coefficients in field:
                parts = [Fraction(c) * v for c, v in zip(coefficients, (1, Fraction(x), Fraction(y)))]
                exact.append(sum(parts))
                terms.append(sum(map(abs, parts)))
        c = e / (1 - nu * nu)
        d = [[c, c * nu, 0], [c * nu, c, 0], [0, 0, c * (1 - nu) / 2]]
        k = [[0] * len(dofs) for _ in dofs]
        recover = []
        for tri in elements:
            (x0, y0), (x1, y1), (x2, y2) = [tuple(map(Fraction, nodes[n])) for n in tri]
            det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            gx = [(y1 - y2) / det, (y2 - y0) / det, (y0 - y1) / det]
            gy = [(x2 - x1) / det, (x0 - x2) / det, (x1 - x0) / det]
            b = [[v for g in gx for v in (g, 0)], [v for g in gy for v in (0, g)],
                 [v for pair in zip(gy, gx) for v in pair]]
            own = [2 * n + a for n in tri for a in (0, 1)]
            db = [[sum(d[r][s] * b[s][j] for s in range(3)) for j in range(6)] for r in range(3)]
            for i in range(6):
                for j in range(6):
                    k[own[i]][own[j]] += sum(b[r][i] * db[r][j] for r in range(3)) * abs(det) / 2 * t
            recover.append((own, db, [[sum(abs(d[r][s] * b[s][j]) for s in range(3))
                                       for j in range(6)] for r in range(3)]))
        free = [i for i in dofs if (i // 2, i % 2) not in fixes]
        # Gauss-Jordan on [K_ff | 1].
        rows = [[k[i][j] for j in free] + [int(i == j) for j in free] for i in free]
        for p in range(len(free)):
            rows[p] = [v / rows[p][p] for v in rows[p]]
            for q in range(len(free)):
                if q != p:
                    rows[q] = [a - rows[q][p] * b for a, b in zip(rows[q], rows[p])]
        inverse = [row[len(free):] for row in rows]
        gamma = max(sum(1 for v in k[i] if v) for i in free) * Fraction(sys.float_info.epsilon)
        residual = [gamma * sum(abs(k[i][j]) * terms[j] for j in dofs) for i in free]
        bound = [gamma * s for s in terms]
        for i, row in zip(free, inverse):
            bound[i] = sum(abs(a) * r for a, r in zip(row, residual))
        # A record that meets the bound is right to about twelve digits.
        self.assertLess(max(bound), max(map(abs, exact)) / 10 ** 12)
        spread = [b + gamma * s for b, s in zip(bound, terms)]

        for name in ("patch_linear_field", "patch_linear_field.21916da"):
            with self.subTest(record=name):
                out, stresses, _ = parse((self.GOLDEN / f"{name}.stdout").read_text())
                self.assertEqual((len(out), len(stresses)), (len(nodes), len(elements)))
                for i in dofs:
                    got = Fraction(out[i // 2][2 + i % 2])
                    self.assertLessEqual(abs(got - exact[i]), bound[i])
                for row, (own, db, absolute) in zip(stresses, recover):
                    for r in range(3):
                        want = sum(db[r][j] * exact[own[j]] for j in range(6))
                        self.assertLessEqual(abs(Fraction(row[r]) - want),
                                             sum(absolute[r][j] * spread[own[j]] for j in range(6)))
                for i in dofs:
                    if i in free:
                        continue
                    want = sum(k[i][j] * exact[j] for j in dofs)
                    self.assertLessEqual(abs(Fraction(out[i // 2][4 + i % 2]) - want),
                                         sum(abs(k[i][j]) * spread[j] for j in dofs))


if __name__ == "__main__":
    unittest.main()
