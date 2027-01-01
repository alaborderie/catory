"""Tests of the built binary, standard library only.

Expected values come from closed-form solutions, or from internal forces
recomputed here from the 6x6 isotropic matrix and strain operator, written
independently of the solver. The solver accepts a relative residual of 1e-8 and
targets 1e-10; the meshes here are small and well conditioned, so 1e-7 holds.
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
BINARY = Path(os.environ.get("SOLID_BINARY", ROOT / "build" / "solid"))
REL = 1e-7
STRAINS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))  # xx yy zz xy yz zx


def run(text, options=()):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        return subprocess.run([str(BINARY), *options, str(path)], capture_output=True, text=True, timeout=120)


def model_text(nodes, elements, fixes, forces, e=210e9, nu=0.3,
               plastic=None, plastic_elements=None, fractions=None,
               hyperelastic=False, frictions=None):
    """`nodes` [(x, y, z)], `elements` [(i, j, k, l)], `fixes` and `forces`
    {(node, axis): value}; indices from 0 here, from 1 in the file.
    `plastic` is (sy, H), `plastic_elements` maps an element index to
    (sy, H), `fractions` is a sequence of load/displacement fractions,
    `frictions` maps a node index to (gap, mu)."""
    lines = [f"material {e!r} {nu!r}"]
    if hyperelastic:
        lines.append("hyperelastic")
    if plastic is not None:
        lines.append(f"plastic {plastic[0]!r} {plastic[1]!r}")
    lines += [f"node {i + 1} {x!r} {y!r} {z!r}" for i, (x, y, z) in enumerate(nodes)]
    lines += [f"element {i + 1} " + " ".join(str(n + 1) for n in tet) for i, tet in enumerate(elements)]
    lines += [f"plastic_element {i + 1} {value[0]!r} {value[1]!r}"
              for i, value in (plastic_elements or {}).items()]
    lines += [f"friction {n + 1} {gap!r} {mu!r}"
              for n, (gap, mu) in (frictions or {}).items()]
    lines += [f"fix {n + 1} {'xyz'[a]} {v!r}" for (n, a), v in fixes.items()]
    lines += [f"force {n + 1} {'xyz'[a]} {v!r}" for (n, a), v in forces.items()]
    if fractions is not None:
        lines.append("fractions " + " ".join(repr(v) for v in fractions))
    return "\n".join(lines) + "\n"


def parse(output):
    nodes, elements, info = [], [], {}
    for line in output.splitlines():
        fields = line.split()
        if fields[0] == "node":
            assert int(fields[1]) == len(nodes) + 1
            nodes.append([float(v) for v in fields[2:]])  # x y z ux uy uz rx ry rz
        elif fields[0] == "element":
            assert int(fields[1]) == len(elements) + 1
            elements.append([float(v) for v in fields[2:]])  # 6 stresses, von Mises
        elif fields[1] == "dofs":
            info["total"], info["free"] = int(fields[3]), int(fields[5])
        elif fields[1] == "solver":
            info["iterations"] = int(fields[5])
            info["residual"] = float(fields[7])
        elif fields[1] == "equilibrium":
            info["equilibrium"] = [float(v) for v in fields[3::2]]
    return nodes, elements, info


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def shape(points):
    """Volume and gradients: grad N_i is normal to the face opposite corner i."""
    gradients = []
    for i in range(4):
        a, b, c = (points[j] for j in range(4) if j != i)
        normal = cross(sub(b, a), sub(c, a))
        height = dot(normal, sub(points[i], a))
        gradients.append([n / height for n in normal])
    volume = abs(dot(sub(points[1], points[0]), cross(sub(points[2], points[0]), sub(points[3], points[0])))) / 6
    return volume, gradients


def law(strain, e, nu):
    """Stress from engineering strain (exx eyy ezz gxy gyz gzx)."""
    c = e / ((1 + nu) * (1 - 2 * nu))
    d = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            d[i][j] = c * (1 - nu if i == j else nu)
        d[i + 3][i + 3] = e / (2 * (1 + nu))
    return [dot(row, strain) for row in d]


def internal_forces(nodes, elements, u, e, nu):
    """K u as the sum of V B^T D B u over the elements."""
    total = [0.0] * (3 * len(nodes))
    for tet in elements:
        volume, gradients = shape([nodes[i] for i in tet])
        b = [[0.0] * 12 for _ in range(6)]
        for n, g in enumerate(gradients):
            for row, (p, q) in enumerate(STRAINS):
                b[row][3 * n + p] += g[q]
                if p != q:
                    b[row][3 * n + q] += g[p]
        local = [u[3 * i + a] for i in tet for a in range(3)]
        stress = law([dot(row, local) for row in b], e, nu)
        for n, i in enumerate(tet):
            for a in range(3):
                total[3 * i + a] += volume * sum(b[r][3 * n + a] * stress[r] for r in range(6))
    return total


def box(nx, ny, nz, size, distort=0.0):
    """Conforming mesh: six tetrahedra around the main diagonal of each cell.
    Interior nodes are moved, boundary nodes stay on the box faces."""
    counts = (nx, ny, nz)
    nodes, index = [], {}
    for k, j, i in itertools.product(range(nz + 1), range(ny + 1), range(nx + 1)):
        cell = (i, j, k)
        point = [size[a] * cell[a] / counts[a] for a in range(3)]
        if all(0 < cell[a] < counts[a] for a in range(3)):
            for a in range(3):
                point[a] += distort * size[a] / counts[a] * math.sin(3 * i + 5 * j + 7 * k + 2 * a + 1)
        index[cell] = len(nodes)
        nodes.append(tuple(point))
    elements = []
    for k, j, i in itertools.product(range(nz), range(ny), range(nx)):
        for order in itertools.permutations(range(3)):
            at = [i, j, k]
            tet = [index[tuple(at)]]
            for axis in order:
                at[axis] += 1
                tet.append(index[tuple(at)])
            elements.append(tuple(tet))
    return nodes, elements


def boundary_faces(nodes, elements):
    """(face nodes, outward area vector) for the faces of a single element."""
    seen = {}
    for tet in elements:
        for i in range(4):
            face = tuple(tet[j] for j in range(4) if j != i)
            seen.setdefault(frozenset(face), []).append((face, tet[i]))
    for owners in seen.values():
        if len(owners) == 1:
            (a, b, c), opposite = owners[0]
            area = [v / 2 for v in cross(sub(nodes[b], nodes[a]), sub(nodes[c], nodes[a]))]
            if dot(area, sub(nodes[opposite], nodes[a])) > 0:
                area = [-v for v in area]
            yield (a, b, c), area


def traction_forces(nodes, elements, stress):
    """Consistent nodal forces of the uniform stress (xx yy zz xy yz zx)."""
    xx, yy, zz, xy, yz, zx = stress
    tensor = ((xx, xy, zx), (xy, yy, yz), (zx, yz, zz))
    forces = {}
    for face, area in boundary_faces(nodes, elements):
        for a in range(3):
            share = dot(tensor[a], area) / 3
            for n in face:
                forces[(n, a)] = forces.get((n, a), 0.0) + share
    return {k: v for k, v in forces.items() if abs(v) > 1e-9 * max(map(abs, stress)) * 1e-3}


def von_mises(s):
    xx, yy, zz, xy, yz, zx = s
    half, root3 = math.sqrt(0.5), math.sqrt(3)
    # hypot does not overflow or underflow on the squares.
    return math.hypot(half * (xx - yy), half * (yy - zz), half * (zz - xx),
                      root3 * xy, root3 * yz, root3 * zx)


def minimal_supports(nodes):
    """3-2-1 supports on three corners of the box: they remove the six rigid
    motions and carry no load when the applied forces are self-balanced."""
    def at(point):
        return min(range(len(nodes)), key=lambda n: math.dist(nodes[n], point))
    width = max(p[0] for p in nodes)
    depth = max(p[1] for p in nodes)
    origin, along_x, along_y = at((0, 0, 0)), at((width, 0, 0)), at((0, depth, 0))
    return {(origin, 0): 0.0, (origin, 1): 0.0, (origin, 2): 0.0,
            (along_x, 1): 0.0, (along_x, 2): 0.0, (along_y, 2): 0.0}


def rotation(a=0.7, b=-0.4, c=1.1):
    def turn(axis, t):
        p, q = (axis + 1) % 3, (axis + 2) % 3
        m = [[float(i == j) for j in range(3)] for i in range(3)]
        m[p][p] = m[q][q] = math.cos(t)
        m[p][q], m[q][p] = -math.sin(t), math.sin(t)
        return m
    product = lambda x, y: [[dot(row, col) for col in zip(*y)] for row in x]
    return product(turn(2, c), product(turn(1, b), turn(0, a)))


class Base(unittest.TestCase):
    E, NU = 70e9, 0.33

    def solve(self, *args, **kwargs):
        result = run(model_text(*args, **kwargs))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return parse(result.stdout)

    def close(self, got, want, scale, tolerance=REL):
        self.assertLessEqual(abs(got - want), tolerance * scale, f"got {got!r}, want {want!r}")

    def check_stresses(self, out_elements, stress):
        level = max(map(abs, stress))
        for row in out_elements:
            for got, want in zip(row[:6], stress):
                self.close(got, want, level)
            self.close(row[6], von_mises(stress), level)

    def check_residual(self, nodes, elements, out, fixes, forces, e, nu, scale):
        """Reactions equal K u - f, and f balances K u on every free dof."""
        u = [v for row in out for v in row[3:6]]
        internal = internal_forces(nodes, elements, u, e, nu)
        for n, row in enumerate(out):
            for a in range(3):
                residual = internal[3 * n + a] - forces.get((n, a), 0.0)
                self.close(row[6 + a], residual, scale, 1e-6)
                if (n, a) not in fixes:
                    self.close(residual, 0.0, scale, 1e-6)

    def check_balance(self, nodes, out, fixes, forces, scale):
        """Loads and reactions have no resultant and no moment about the origin."""
        total = [0.0] * 3
        moment = [0.0] * 3
        for n, row in enumerate(out):
            f = [forces.get((n, a), 0.0) + (row[6 + a] if (n, a) in fixes else 0.0) for a in range(3)]
            total = [t + v for t, v in zip(total, f)]
            moment = [m + v for m, v in zip(moment, cross(nodes[n], f))]
        for value in total + moment:
            self.close(value, 0.0, scale, 1e-6)


class AnalyticTests(Base):
    SIZE = (2.0, 1.0, 0.5)

    def mesh(self, distort=0.25):
        return box(4, 3, 3, self.SIZE, distort)

    def test_traction_and_poisson(self):
        nodes, elements = self.mesh()
        for sigma in (100e6, -100e6):
            stress = (sigma, 0, 0, 0, 0, 0)
            forces = traction_forces(nodes, elements, stress)
            forces = {k: v for k, v in forces.items() if nodes[k[0]][0] == self.SIZE[0]}
            origin = nodes.index((0.0, 0.0, 0.0))
            along_y = nodes.index((0.0, self.SIZE[1], 0.0))
            fixes = {(n, 0): 0.0 for n, p in enumerate(nodes) if p[0] == 0.0}
            fixes.update({(origin, 1): 0.0, (origin, 2): 0.0, (along_y, 2): 0.0})
            out, out_elements, info = self.solve(nodes, elements, fixes, forces, self.E, self.NU)
            strain = sigma / self.E
            for (x, y, z), row in zip(nodes, out):
                for got, want in zip(row[3:6], (strain * x, -self.NU * strain * y, -self.NU * strain * z)):
                    self.close(got, want, abs(strain) * self.SIZE[0])
            self.check_stresses(out_elements, stress)
            area = self.SIZE[1] * self.SIZE[2]
            self.close(sum(out[n][6] for n, a in fixes if a == 0), -sigma * area, abs(sigma) * area)
            self.assertEqual((info["total"], info["free"]), (3 * len(nodes), 3 * len(nodes) - len(fixes)))
            self.assertLessEqual(info["residual"], 1e-8)

    def test_each_shear(self):
        nodes, elements = self.mesh()
        tau = 50e6
        for component in (3, 4, 5):
            stress = [0.0] * 6
            stress[component] = tau
            forces = traction_forces(nodes, elements, stress)
            fixes = minimal_supports(nodes)
            out, out_elements, _ = self.solve(nodes, elements, fixes, forces, self.E, self.NU)
            self.check_stresses(out_elements, stress)
            for row in out:
                for reaction in row[6:9]:
                    self.close(reaction, 0.0, tau)
            self.check_residual(nodes, elements, out, fixes, forces, self.E, self.NU, tau)

    def test_general_stress_and_rotated_frame(self):
        """The same body and tractions, turned: displacements turn with them."""
        nodes, elements = self.mesh()
        stress = (80e6, -30e6, 45e6, 20e6, -15e6, 10e6)
        r = rotation()
        turn = lambda p: tuple(dot(row, p) for row in r)
        xx, yy, zz, xy, yz, zx = stress
        tensor = ((xx, xy, zx), (xy, yy, yz), (zx, yz, zz))
        turned = [[sum(r[i][k] * tensor[k][l] * r[j][l] for k in range(3) for l in range(3))
                   for j in range(3)] for i in range(3)]
        turned_stress = [turned[p][q] for p, q in STRAINS]
        self.assertAlmostEqual(von_mises(turned_stress) / von_mises(stress), 1.0, places=12)

        # Linear displacement of the uniform stress, without rotation at the origin.
        trace = xx + yy + zz
        strain = [[((1 + self.NU) * tensor[i][j] - (self.NU * trace if i == j else 0)) / self.E
                   for j in range(3)] for i in range(3)]
        for points, want, tensor_strain in (
                (nodes, stress, strain),
                ([turn(p) for p in nodes], turned_stress,
                 [[sum(r[i][k] * strain[k][l] * r[j][l] for k in range(3) for l in range(3))
                   for j in range(3)] for i in range(3)])):
            boundary = {n for face, _ in boundary_faces(points, elements) for n in face}
            fixes = {(n, a): dot(tensor_strain[a], points[n]) for n in boundary for a in range(3)}
            out, out_elements, info = self.solve(points, elements, fixes, {}, self.E, self.NU)
            self.check_stresses(out_elements, want)
            size = max(abs(dot(row, p)) for row in tensor_strain for p in points)
            for p, row in zip(points, out):
                for a in range(3):
                    self.close(row[3 + a], dot(tensor_strain[a], p), size)
            self.assertGreater(info["free"], 0)

    def test_patch_with_interior_nodes(self):
        """A linear field on the boundary is reproduced inside, without force."""
        nodes, elements = box(3, 3, 3, (1.0, 1.0, 1.0), distort=0.25)
        matrix = ((2e-3, 5e-4, -3e-4), (-7e-4, 1e-3, 2e-4), (4e-4, -6e-4, -1.5e-3))
        field = lambda p: [1e-4 * (a + 1) + dot(matrix[a], p) for a in range(3)]
        strain = [matrix[p][q] + (matrix[q][p] if p != q else 0.0) for p, q in STRAINS]
        stress = law(strain, self.E, self.NU)
        boundary = {n for face, _ in boundary_faces(nodes, elements) for n in face}
        self.assertEqual(len(nodes) - len(boundary), 8)
        fixes = {(n, a): field(nodes[n])[a] for n in boundary for a in range(3)}
        out, out_elements, info = self.solve(nodes, elements, fixes, {}, self.E, self.NU)
        for p, row in zip(nodes, out):
            for got, want in zip(row[3:6], field(p)):
                self.close(got, want, 3e-3)
        self.check_stresses(out_elements, stress)
        level = max(map(abs, stress))
        for n in set(range(len(nodes))) - boundary:
            for reaction in out[n][6:9]:
                self.close(reaction, 0.0, level)
        for value in info["equilibrium"]:
            self.close(value, 0.0, level)
        self.assertEqual(info["free"], 24)
        self.assertGreater(info["iterations"], 0)

    def test_single_interior_node_and_either_orientation(self):
        corners = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        nodes = corners + [(0.17, 0.41, 0.23)]
        elements = [(1, 2, 3, 4), (0, 2, 3, 4), (0, 1, 3, 4), (0, 1, 2, 4)]
        field = lambda p: (1e-3 * p[0] + 2e-3 * p[1], -1e-3 * p[2], 3e-3 * p[0] + 5e-4 * p[2])
        stress = law((1e-3, 0.0, 5e-4, 2e-3, -1e-3, 3e-3), self.E, self.NU)
        fixes = {(n, a): field(nodes[n])[a] for n in range(4) for a in range(3)}
        for mesh in (elements, [(b, a, c, d) for a, b, c, d in elements]):
            out, out_elements, _ = self.solve(nodes, mesh, fixes, {}, self.E, self.NU)
            for got, want in zip(out[4][3:6], field(nodes[4])):
                self.close(got, want, 3e-3)
            self.check_stresses(out_elements, stress)

    def test_clamped_beam_residual_and_reactions(self):
        nodes, elements = box(8, 2, 2, (2.0, 0.3, 0.2), distort=0.2)
        fixes = {(n, a): 0.0 for n, p in enumerate(nodes) if p[0] == 0.0 for a in range(3)}
        tip = len(nodes) - 1
        forces = {(tip, 0): 300.0, (tip, 1): 150.0, (tip, 2): -1000.0}
        out, _, info = self.solve(nodes, elements, fixes, forces, 210e9, 0.3)
        self.check_residual(nodes, elements, out, fixes, forces, 210e9, 0.3, 1000.0)
        self.check_balance(nodes, out, fixes, forces, 2000.0)
        self.assertLess(out[tip][5], 0.0)
        self.assertLessEqual(info["residual"], 1e-8)

    def test_prescribed_rigid_motion_has_no_stress(self):
        nodes, elements = box(2, 2, 2, (1.0, 1.0, 1.0), distort=0.2)
        move = lambda p: (5.0 - 1e-3 * p[1] + 2e-3 * p[2], -2.0 + 1e-3 * p[0] - 3e-3 * p[2],
                          1.0 - 2e-3 * p[0] + 3e-3 * p[1])
        corners = [nodes.index(p) for p in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]
        fixes = {(n, a): move(nodes[n])[a] for n in corners for a in range(3)}
        out, out_elements, _ = self.solve(nodes, elements, fixes, {}, 210e9, 0.3)
        for p, row in zip(nodes, out):
            for got, want in zip(row[3:6], move(p)):
                self.close(got, want, 5.0)
        for row in out_elements:
            self.assertLess(row[6], 210e9 * 3e-3 * 1e-6)

    def test_scales_and_element_sizes(self):
        """Stiffness grows with E and length in 3D: extreme values of both."""
        for length, young, sigma in ((1e-100, 210e9, 1e6), (1e100, 210e9, 1e6),
                                     (1.0, 1e-200, 1e-205), (1.0, 1e200, 1e195)):
            nodes, elements = box(2, 1, 1, (2 * length, length, length))
            stress = (sigma, 0, 0, 0, 0, 0)
            forces = traction_forces_scaled(nodes, elements, stress, length)
            out, out_elements, _ = self.solve(nodes, elements, minimal_supports(nodes), forces, young, 0.25)
            self.check_stresses(out_elements, stress)
            strain = sigma / young
            self.close(max(row[3] for row in out), strain * 2 * length, strain * 2 * length)

    def test_small_load_beside_a_large_one_on_a_shared_support(self):
        """Two bodies sharing only supported dofs are separate linear systems."""
        nodes = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                 (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)]
        elements = [(0, 1, 2, 3), (0, 4, 5, 6)]
        fixes = {(n, a): 0.0 for n in (0, 2, 3, 5, 6) for a in range(3)}
        large, small = 1e6, 1e-5
        forces = {(1, 0): large, (4, 0): small}
        out, out_elements, _ = self.solve(nodes, elements, fixes, forces, 210e9, 0.0)
        # One free node each, nu = 0: the x dof couples only to itself, with
        # stiffness E V (dN/dx)^2 = E / 6, so |u| = 6 F / E.
        self.close(out[1][3], 6 * large / 210e9, 6 * large / 210e9)
        self.close(out[4][3], 6 * small / 210e9, 6 * small / 210e9)
        self.close(out_elements[1][0], -6 * small, 6 * small)
        self.check_residual(nodes, elements, out, fixes, forces, 210e9, 0.0, large)
        internal = internal_forces(nodes, elements, [v for row in out for v in row[3:6]], 210e9, 0.0)
        self.close(internal[3 * 4], small, small)


def traction_forces_scaled(nodes, elements, stress, length):
    """Forces computed on the unit box, then scaled by length^2."""
    unit = [tuple(v / length for v in p) for p in nodes]
    return {k: v * length * length for k, v in traction_forces(unit, elements, stress).items()}


class RepeatedForces(Base):
    """Several `force` lines on one dof add up to their exact sum, rounded once.
    Unit cube of T4 in uniaxial stress of 1 Pa: nodal loads are fractions of 1 N."""

    def setUp(self):
        self.nodes, self.elements = box(1, 1, 1, (1.0, 1.0, 1.0))
        loads = traction_forces(self.nodes, self.elements, (1.0, 0, 0, 0, 0, 0))
        self.loads = [(n, v) for (n, a), v in loads.items() if a == 0 and self.nodes[n][0] == 1.0]
        origin = self.nodes.index((0.0, 0.0, 0.0))
        along_y = self.nodes.index((0.0, 1.0, 0.0))
        self.fixes = {(n, 0): 0.0 for n, p in enumerate(self.nodes) if p[0] == 0.0}
        self.fixes.update({(origin, 1): 0.0, (origin, 2): 0.0, (along_y, 2): 0.0})

    def run_lines(self, forces, *options):
        """`forces` [(node, value)] along x, written in this order after the mesh."""
        text = model_text(self.nodes, self.elements, self.fixes, {}, self.E, self.NU)
        text += "".join(f"force {n + 1} x {v!r}\n" for n, v in forces)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text(text)
            result = subprocess.run([str(BINARY), *options, str(path)],
                                    capture_output=True, text=True, timeout=120)
        return result, len(text.splitlines())

    def test_cancelling_terms_keep_the_load_in_every_order(self):
        for options in ((), ("--direct",)):
            result, _ = self.run_lines(self.loads, *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = result.stdout
            nodes, _, info = parse(expected)
            strain = 1.0 / self.E
            for (x, y, z), row in zip(self.nodes, nodes):
                for got, want in zip(row[3:6], (strain * x, -self.NU * strain * y, -self.NU * strain * z)):
                    self.close(got, want, strain)
            self.close(sum(nodes[n][6] for n, a in self.fixes if a == 0), -1.0, 1.0)
            for value in info["equilibrium"]:
                self.close(value, 0.0, 1.0)
            for order in itertools.permutations((1e16, None, -1e16)):
                with self.subTest(options=options, order=order):
                    forces = [(n, f if v is None else v) for v in order for n, f in self.loads]
                    result, _ = self.run_lines(forces, *options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, expected)

    def test_only_an_overflowing_total_is_refused(self):
        top = sys.float_info.max
        node = self.loads[0][0]
        for terms in ((top, top), (-top, -top), (top, top, top), (top, -1.0, top, 1.0)):
            with self.subTest(terms=terms):
                result, lines = self.run_lines([(node, v) for v in terms])
                self.assertEqual((result.returncode, result.stdout), (2, ""))
                self.assertIn(f"line {lines}: summed force overflows", result.stderr)
        # Intermediate sums beyond the range are not an error.
        result, _ = self.run_lines(self.loads + [(node, v) for v in (top, top, -top, -top)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, self.run_lines(self.loads)[0].stdout)


class Rejections(Base):
    TET = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    HELD = {(n, a): 0.0 for n in range(3) for a in range(3)}

    def refused(self, text, message, status=2):
        result = run(text)
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(message, result.stderr)

    def test_baseline_is_accepted(self):
        self.solve(self.TET, [(0, 1, 2, 3)], self.HELD, {(3, 2): 1.0})

    def test_invalid_input(self):
        good = model_text(self.TET, [(0, 1, 2, 3)], self.HELD, {})
        for text, message in (
                (good.replace("material 210000000000.0 0.3\n", ""), "missing 'material'"),
                (good.replace(" 0.3\n", " 0.5\n", 1), "nu must satisfy"),
                (good.replace("material 210000000000.0", "material -1"), "E must be greater than zero"),
                (good + "thickness 0.1\n", "unknown keyword 'thickness'"),
                (good + "node 5 0 0\n", "expected: node id x_m y_m z_m"),
                (good + "node 6 0 0 0\n", "node ids must be"),
                (good + "element 2 1 2 3\n", "expected: element id n1 n2 n3 n4"),
                (good + "element 2 1 2 3 9\n", "node 9 does not exist"),
                (good + "fix 1 w 0\n", "is not x, y or z"),
                (good + "fix 1 x 0\n", "already fixed"),
                (good + "force 9 x 1\n", "node does not exist"),
                (good + "force 4 x nan\n", "not finite"),
                (good + "force 4 x abc\n", "is not a number"),
                ("material 1 0\n", "no element")):
            with self.subTest(message=message):
                self.refused(text, message)

    def test_degenerate_tetrahedra(self):
        flat = self.TET[:3] + [(0.3, 0.3, 0.0)]
        nearly = self.TET[:3] + [(0.3, 0.3, 1e-13)]
        for nodes, elements in ((flat, [(0, 1, 2, 3)]), (nearly, [(0, 1, 2, 3)]),
                                (self.TET, [(0, 1, 2, 2)]), ([(0.0, 0.0, 0.0)] * 4, [(0, 1, 2, 3)])):
            self.refused(model_text(nodes, elements, self.HELD, {}), "element 1 is degenerate")

    def test_orphan_node(self):
        self.refused(model_text(self.TET + [(5.0, 5.0, 5.0)], [(0, 1, 2, 3)], self.HELD, {}),
                     "node 5 belongs to no element")

    def test_missing_supports(self):
        one = [(0, 1, 2, 3)]
        line = {(n, a): 0.0 for n in (0, 1) for a in range(3)}
        for fixes in ({}, {(n, 0): 0.0 for n in range(4)}, line):
            self.refused(model_text(self.TET, one, fixes, {(3, 2): 1.0}), "mechanism")
        # Six well-placed dofs are enough.
        self.solve(self.TET, one, minimal_supports(self.TET), {})

    def test_hinges_between_parts(self):
        """A held tetrahedron with a second one on an edge, then on a node."""
        edge = self.TET + [(1.0, 1.0, 0.0), (1.0, 1.0, 1.0)]
        on_edge = [(0, 1, 2, 3), (1, 2, 4, 5)]
        held = {(n, a): 0.0 for n in range(4) for a in range(3)}
        self.refused(model_text(edge, on_edge, held, {}), "part containing element 2 (2 part(s)")
        self.solve(edge, on_edge, {**held, (4, 2): 0.0}, {(5, 0): 1.0})

        point = self.TET + [(2.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 1.0)]
        on_node = [(0, 1, 2, 3), (1, 4, 5, 6)]
        for extra in ({}, {(4, 1): 0.0, (4, 2): 0.0}):
            self.refused(model_text(point, on_node, {**held, **extra}, {}), "mechanism")
        self.solve(point, on_node, {**held, (4, 1): 0.0, (4, 2): 0.0, (5, 2): 0.0}, {(6, 0): 1.0})

    def test_rotation_about_two_clamped_nodes(self):
        """Nodes 1 and 2 clamped, node 3 held in z. With node 3 above node 1
        the body still turns about edge 1-2, however that edge is tilted. Moving
        node 3 sideways by `lever` gives the support an arm and removes it."""
        clamped = {(n, a): 0.0 for n in (0, 1) for a in range(3)}
        for tilt in (0.0, 1e-12, 8e-9, 1e-6, 0.3):
            for scale in (1e-100, 1.0, 1e100):
                for lever in (0.0, 1e-13, 1e-6, 0.5):
                    nodes = [(0.0, 0.0, 0.0), (1.0, tilt, 0.0), (0.0, lever, 1.0), (0.0, 1.0, 0.0)]
                    nodes = [tuple(scale * v for v in p) for p in nodes]
                    text = model_text(nodes, [(0, 1, 2, 3)], {**clamped, (2, 2): 0.0}, {})
                    with self.subTest(tilt=tilt, scale=scale, lever=lever):
                        if lever < 1e-9:
                            self.refused(text, "mechanism")
                        else:
                            self.assertEqual(run(text).returncode, 0, run(text).stderr)

    def test_prescribed_translation_beside_extreme_scales(self):
        """A small stiff body translated along x, one x dof left free, beside a
        unit body translated by 1 m. Each translation is removed before the
        solve, so the answer is exact. Supports that spread beyond their value
        nearest zero are kept, and the model is refused when stiffness times
        displacement then underflows."""
        def body(origin, size):
            return [origin] + [tuple(origin[a] + size * (a == b) for a in range(3)) for b in range(3)]

        def model(size, unit, small):
            """`unit` and `small`: ux of the first three and of the last support."""
            nodes = body((2.0, 2.0, 2.0), 1.0) + body((0.0, 0.0, 0.0), size)
            fixes = {(n, a): 0.0 for n in range(8) for a in range(3)}
            fixes.update({(n, 0): unit[n == 3] if n < 4 else small[n == 7] for n in range(8)})
            del fixes[(5, 0)]
            return model_text(nodes, [(0, 1, 2, 3), (4, 5, 6, 7)], fixes, {}, 1e300, 0.0)

        extreme = ((1e-40, 1e-300), (1e-90, 1e-250), (1e-10, 1e-300))
        for size, shift in extreme + ((1e-40, 1e-200), (1.0, 1e-300), (1e-40, 1.0)):
            with self.subTest(size=size, shift=shift):
                result = run(model(size, (1.0, 1.0), (shift, shift)))
                self.assertEqual(result.returncode, 0, result.stderr)
                nodes, elements, _ = parse(result.stdout)
                self.assertEqual([row[3:] for row in nodes],
                                 [[ux, 0.0, 0.0, 0.0, 0.0, 0.0] for ux in [1.0] * 4 + [shift] * 4])
                self.assertEqual(elements, [[0.0] * 7] * 2)
        for size, shift in extreme:
            with self.subTest(size=size, shift=shift, spread=True):
                self.refused(model(size, (1.0, 3.0), (0.0, shift)), "underflows", status=1)

    def test_command_line_and_range(self):
        for args, message in (([], "usage"), (["/nonexistent"], "cannot read")):
            result = subprocess.run([str(BINARY), *args], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)
        self.refused(model_text(self.TET, [(0, 1, 2, 3)], self.HELD, {(3, 2): 1e300}, e=1e-300),
                     "range", status=1)


def parse_fraction_diagnostics(stderr):
    """Per-fraction stderr lines from the nonlinear or linear-fraction path."""
    records = {}
    iteration_re = re.compile(
        r"^# fraction (?P<f>\S+): iteration (?P<k>\d+) residual_norm (?P<r>\S+)$")
    summary_re = re.compile(
        r"^# fraction (?P<f>\S+): newton iterations (?P<n>\d+) "
        r"accepted_residual_norm (?P<r>\S+)$")
    for line in stderr.splitlines():
        match = iteration_re.match(line)
        if match:
            item = records.setdefault(float(match.group("f")), {
                "iterations": [], "newton": None, "accepted": None})
            item["iterations"].append(
                (int(match.group("k")), float(match.group("r"))))
            continue
        match = summary_re.match(line)
        if match:
            item = records.setdefault(float(match.group("f")), {
                "iterations": [], "newton": None, "accepted": None})
            item["newton"] = int(match.group("n"))
            item["accepted"] = float(match.group("r"))
    return records


def uniaxial_strain_series(e, nu, sy, hardening, peak_strain, fractions):
    """Exact uniaxial stress response under prescribed axial strain, in
    Fractions. Tracks signed axial plastic strain, cumulative p and lateral
    plastic strain (-p/2 in monotonic loading, +dp/2 on reverse flow)."""
    e, nu, sy, hardening, peak_strain = map(Fraction, (e, nu, sy, hardening, peak_strain))
    p = Fraction(0)
    eps_p = Fraction(0)
    eps_p_lateral = Fraction(0)
    out = []
    for value in fractions:
        total = Fraction(value) * peak_strain
        trial = e * (total - eps_p)
        yield_now = sy + hardening * p
        if trial > yield_now:
            dp = (trial - yield_now) / (e + hardening)
            if dp > 0:
                p = p + dp
                eps_p = eps_p + dp
                eps_p_lateral = eps_p_lateral - dp / 2
            stress = sy + hardening * p
        elif trial < -yield_now:
            dp = (-trial - yield_now) / (e + hardening)
            if dp > 0:
                p = p + dp
                eps_p = eps_p - dp
                eps_p_lateral = eps_p_lateral + dp / 2
            stress = -(sy + hardening * p)
        else:
            stress = trial
        lateral = -nu * stress / e + eps_p_lateral
        out.append((stress, p, eps_p, eps_p_lateral, total, lateral))
    return out


def uniaxial_cube_text(nu, fractions, nx=2, distort=0.2, e=100e9,
                       sy=100e6, hardening=25e9, peak=3.5e-3):
    nodes, elements = box(nx, nx, nx, (1.0, 1.0, 1.0), distort=distort)
    fixes = {}
    for n, (x, y, z) in enumerate(nodes):
        if abs(x) < 1e-12:
            fixes[(n, 0)] = 0.0
        elif abs(x - 1.0) < 1e-12:
            fixes[(n, 0)] = peak
        if abs(y) < 1e-12:
            fixes[(n, 1)] = 0.0
        if abs(z) < 1e-12:
            fixes[(n, 2)] = 0.0
    return model_text(nodes, elements, fixes, {}, e, nu,
                      plastic=(sy, hardening), fractions=fractions)


def golden_models():
    """Linear models whose stdout bytes are recorded in tests/golden/."""
    models = []
    models.append(("block_example", (ROOT / "examples" / "block.txt").read_text(), ()))
    nodes, elements = box(4, 3, 3, (2.0, 1.0, 0.5), distort=0.25)
    stress = (100e6, 0.0, 0.0, 0.0, 0.0, 0.0)
    forces = {k: v for k, v in traction_forces(nodes, elements, stress).items()
              if nodes[k[0]][0] == 2.0}
    origin = nodes.index((0.0, 0.0, 0.0))
    along_y = nodes.index((0.0, 1.0, 0.0))
    fixes = {(n, 0): 0.0 for n, p in enumerate(nodes) if p[0] == 0.0}
    fixes.update({(origin, 1): 0.0, (origin, 2): 0.0, (along_y, 2): 0.0})
    models.append(("traction_poisson",
                   model_text(nodes, elements, fixes, forces, 70e9, 0.33), ()))
    nodes, elements = box(3, 3, 3, (1.0, 1.0, 1.0), distort=0.25)
    matrix = ((2e-3, 5e-4, -3e-4), (-7e-4, 1e-3, 2e-4), (4e-4, -6e-4, -1.5e-3))
    field = lambda p: [1e-4 * (a + 1) + dot(matrix[a], p) for a in range(3)]
    boundary = {n for face, _ in boundary_faces(nodes, elements) for n in face}
    fixes = {(n, a): field(nodes[n])[a] for n in boundary for a in range(3)}
    models.append(("patch_interior",
                   model_text(nodes, elements, fixes, {}, 70e9, 0.33), ()))
    nodes, elements = box(6, 2, 2, (2.0, 0.3, 0.2), distort=0.2)
    fixes = {(n, a): 0.0 for n, p in enumerate(nodes) if p[0] == 0.0 for a in range(3)}
    tip = len(nodes) - 1
    forces = {(tip, 0): 300.0, (tip, 1): 150.0, (tip, 2): -1000.0}
    models.append(("clamped_beam_force",
                   model_text(nodes, elements, fixes, forces, 210e9, 0.3), ()))
    nodes, elements = box(2, 1, 1, (2.0, 1.0, 1.0))
    shear = (0.0, 0.0, 0.0, 50e6, 0.0, 0.0)
    forces = traction_forces(nodes, elements, shear)
    models.append(("shear_direct",
                   model_text(nodes, elements, minimal_supports(nodes), forces,
                              70e9, 0.33), ("--direct",)))
    return models


def parse_friction_diagnostics(stderr):
    """Per-step 3D contact diagnostics keyed by 1-based step index."""
    records = {}
    summary_pattern = re.compile(
        r"^# fraction (?P<f>\S+): contact step (?P<step>\d+) "
        r"active_set_iterations (?P<iters>\d+) "
        r"accepted_residual_norm (?P<res>\S+) "
        r"sum_rx_N (?P<rx>\S+) sum_ry_N (?P<ry>\S+) sum_rz_N (?P<rz>\S+)$")
    friction_pattern = re.compile(
        r"^# fraction (?P<f>\S+): friction step (?P<step>\d+) "
        r"active (?P<active>\d+) open (?P<open>\d+) stick (?P<stick>\d+) "
        r"slip (?P<slipcount>\d+) dissipation_J (?P<diss>\S+) "
        r"cumulative_dissipation_J (?P<cum>\S+) "
        r"max_penetration_M (?P<pen>\S+) max_slip_M (?P<maxslip>\S+) "
        r"sum_fx_N (?P<fx>\S+) sum_fy_N (?P<fy>\S+) sum_fz_N (?P<fz>\S+) "
        r"sum_mx_Nm (?P<mx>\S+) sum_my_Nm (?P<my>\S+) sum_mz_Nm (?P<mz>\S+)$")
    node_pattern = re.compile(
        r"^# fraction (?P<f>\S+): friction step (?P<step>\d+) "
        r"node (?P<node>\d+) status (?P<status>\S+) "
        r"normal_N (?P<n>\S+) tangential_x_N (?P<tx>\S+) "
        r"tangential_y_N (?P<ty>\S+) tangential_N (?P<t>\S+) "
        r"clearance_M (?P<clearance>\S+) slip_x_M (?P<sx>\S+) "
        r"slip_y_M (?P<sy>\S+) slip_M (?P<slip>\S+) "
        r"dissipation_J (?P<diss>\S+) clearance_tol_M (?P<ctol>\S+) "
        r"tangential_tol_M (?P<ttol>\S+) force_tol_N (?P<ftol>\S+)$")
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
                "sum_ry_N": float(match.group("ry")),
                "sum_rz_N": float(match.group("rz")),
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
                "sum_fx_N": float(match.group("fx")),
                "sum_fy_N": float(match.group("fy")),
                "sum_fz_N": float(match.group("fz")),
                "sum_mx_Nm": float(match.group("mx")),
                "sum_my_Nm": float(match.group("my")),
                "sum_mz_Nm": float(match.group("mz")),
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
                "tangential_x_N": float(match.group("tx")),
                "tangential_y_N": float(match.group("ty")),
                "tangential_N": float(match.group("t")),
                "clearance_M": float(match.group("clearance")),
                "slip_x_M": float(match.group("sx")),
                "slip_y_M": float(match.group("sy")),
                "slip_M": float(match.group("slip")),
                "dissipation_J": float(match.group("diss")),
                "clearance_tol_M": float(match.group("ctol")),
                "tangential_tol_M": float(match.group("ttol")),
                "force_tol_N": float(match.group("ftol")),
            }
    return records


def parse_hyperelastic_diagnostics(stderr):
    """Per-fraction stderr lines of the 3D hyperelastic path."""
    records = {}
    iteration_re = re.compile(
        r"^# fraction (?P<f>\S+): iteration (?P<k>\d+) residual_norm (?P<r>\S+)$")
    summary_re = re.compile(
        r"^# fraction (?P<f>\S+): newton iterations (?P<n>\d+) "
        r"accepted_residual_norm (?P<r>\S+) sum_rx_N (?P<rx>\S+) "
        r"sum_ry_N (?P<ry>\S+) sum_rz_N (?P<rz>\S+)$")
    state_re = re.compile(
        r"^# fraction (?P<f>\S+): hyperelastic energy_J (?P<e>\S+) "
        r"min_J (?P<minj>\S+) max_J (?P<maxj>\S+)$")

    def record(fraction):
        return records.setdefault(float(fraction), {
            "iterations": [], "newton": None, "accepted": None,
            "sum_rx_N": None, "sum_ry_N": None, "sum_rz_N": None,
            "energy_J": None, "min_J": None, "max_J": None,
        })

    for line in stderr.splitlines():
        match = iteration_re.match(line)
        if match:
            record(match.group("f"))["iterations"].append(
                (int(match.group("k")), float(match.group("r"))))
            continue
        match = summary_re.match(line)
        if match:
            item = record(match.group("f"))
            item["newton"] = int(match.group("n"))
            item["accepted"] = float(match.group("r"))
            item["sum_rx_N"] = float(match.group("rx"))
            item["sum_ry_N"] = float(match.group("ry"))
            item["sum_rz_N"] = float(match.group("rz"))
            continue
        match = state_re.match(line)
        if match:
            item = record(match.group("f"))
            item["energy_J"] = float(match.group("e"))
            item["min_J"] = float(match.group("minj"))
            item["max_J"] = float(match.group("maxj"))
    return records


def det3(F):
    return (F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1])
            - F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0])
            + F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0]))


def hyper_reference(F, e, nu):
    """Independent 3D compressible neo-Hookean reference (P, sigma, W, J)."""
    mu = e / (2 * (1 + nu))
    lam = e * nu / ((1 + nu) * (1 - 2 * nu))
    J = det3(F)
    # Cofactor matrix C = det(F) F^{-T} by explicit 2x2 minors.
    cof = [[F[1][1] * F[2][2] - F[1][2] * F[2][1],
            F[1][2] * F[2][0] - F[1][0] * F[2][2],
            F[1][0] * F[2][1] - F[1][1] * F[2][0]],
           [F[0][2] * F[2][1] - F[0][1] * F[2][2],
            F[0][0] * F[2][2] - F[0][2] * F[2][0],
            F[0][1] * F[2][0] - F[0][0] * F[2][1]],
           [F[0][1] * F[1][2] - F[0][2] * F[1][1],
            F[0][2] * F[1][0] - F[0][0] * F[1][2],
            F[0][0] * F[1][1] - F[0][1] * F[1][0]]]
    ln_j = math.log(J)
    q = lam * ln_j - mu
    P = [[mu * F[i][j] + q * cof[i][j] / J for j in range(3)]
         for i in range(3)]
    sigma = [[sum(P[i][k] * F[j][k] for k in range(3)) / J for j in range(3)]
             for i in range(3)]
    F2 = sum(F[i][j] ** 2 for i in range(3) for j in range(3))
    W = 0.5 * mu * (F2 - 3) - mu * ln_j + 0.5 * lam * ln_j * ln_j
    return P, sigma, W, J


class Hyperelasticity(Base):
    E, NU = 1000.0, 0.3
    TET = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    ELEMENTS = [(0, 1, 2, 3)]
    VOLUME = 1.0 / 6.0

    def deformation_fixes(self, F):
        fixes = {}
        for n, point in enumerate(self.TET):
            for a in range(3):
                fixes[(n, a)] = sum(F[a][b] * point[b] for b in range(3)) - point[a]
        return fixes

    def solve_hyper(self, text, options=()):
        result = run(text, options)
        self.assertEqual(result.returncode, 0, result.stderr)
        nodes, elements, info = parse(result.stdout)
        states = parse_hyperelastic_diagnostics(result.stderr)
        return nodes, elements, info, states, result

    def check_cauchy(self, row, sigma, tolerance=1e-9):
        voigt = [sigma[0][0], sigma[1][1], sigma[2][2],
                 sigma[0][1], sigma[1][2], sigma[2][0]]
        scale = max(map(abs, voigt))
        for got, want in zip(row[:6], voigt):
            self.close(got, want, scale, tolerance)
        self.close(row[6], von_mises(voigt), scale, tolerance)

    def test_rotation_objectivity_and_rigid_rotation(self):
        R = [[0.6, -0.48, 0.64], [0.8, 0.36, -0.48], [0.0, 0.8, 0.6]]
        # A pure finite rigid rotation is stress free with zero stored energy.
        text = model_text(self.TET, self.ELEMENTS, self.deformation_fixes(R), {},
                          self.E, self.NU, hyperelastic=True)
        nodes, elements, info, states, _ = self.solve_hyper(text)
        for row in elements:
            for value in row:
                self.close(value, 0.0, self.E, 1e-9)
        for row in nodes:
            for value in row[6:9]:
                self.close(value, 0.0, self.E, 1e-9)
        for value in info["equilibrium"]:
            self.close(value, 0.0, self.E, 1e-9)
        state = states[1.0]
        self.close(state["energy_J"], 0.0, self.E, 1e-9)
        self.close(state["min_J"], 1.0, 1.0, 1e-10)
        self.close(state["max_J"], 1.0, 1.0, 1e-10)

        # A general deformation and its left-rotated copy share the energy
        # and determinant, with P and Cauchy stress rotating as tensors.
        F0 = [[1.25, 0.12, -0.08], [-0.15, 1.3, 0.2], [0.1, -0.18, 0.78]]
        RF = [[sum(R[i][k] * F0[k][j] for k in range(3)) for j in range(3)]
              for i in range(3)]
        P_ref, sigma_ref, W_ref, J_ref = hyper_reference(F0, self.E, self.NU)
        _, elements0, _, states0, _ = self.solve_hyper(model_text(
            self.TET, self.ELEMENTS, self.deformation_fixes(F0), {},
            self.E, self.NU, hyperelastic=True))
        nodes1, elements1, info1, states1, _ = self.solve_hyper(model_text(
            self.TET, self.ELEMENTS, self.deformation_fixes(RF), {},
            self.E, self.NU, hyperelastic=True))
        for state in (states0[1.0], states1[1.0]):
            self.close(state["energy_J"], W_ref * self.VOLUME,
                       abs(W_ref) * self.VOLUME, 1e-10)
            self.close(state["min_J"], J_ref, J_ref, 1e-10)
            self.close(state["max_J"], J_ref, J_ref, 1e-10)
        self.check_cauchy(elements0[0], sigma_ref)
        # Check the rotated Cauchy stress equals R sigma R^T.
        turned = [[sum(R[i][a] * sigma_ref[a][b] * R[j][b]
                       for a in range(3) for b in range(3)) for j in range(3)]
                  for i in range(3)]
        self.check_cauchy(elements1[0], turned)
        for value in info1["equilibrium"]:
            self.close(value, 0.0, self.E, 1e-8)
        # The nominal stress P is not symmetric; reactions use P, not sigma.
        self.assertGreater(abs(P_ref[1][0]), 1e-6)

    def test_principal_stretches_under_rotation_and_dead_load(self):
        # E = 1500, nu = 1/4 gives lambda = mu = 600 Pa.
        # Rotate the three principal nominal tractions into spatial axes.
        for stretches in ((1, 1, 1), (1.3, 1, 1), (0.85, 1.12, 1.27), (0.75, 0.9, 1.1)):
            J = math.prod(stretches)
            log_j = math.log(J)
            p = [600 * (x + (log_j - 1) / x) for x in stretches]
            energy = 50 * (sum(x*x for x in stretches) - 3 - 2*log_j + log_j**2)
            for c, s in ((1, 0), (0.6, 0.8)):
                R = ((c, -s, 0), (s, c, 0), (0, 0, 1))
                F = [[row[k] * stretches[k] for k in range(3)] for row in R]
                sigma = [[sum(a[k] * b[k] * stretches[k] * p[k] / J
                              for k in range(3)) for b in R] for a in R]
                forces = [[row[k] * p[k] / 6 for row in R] for k in range(3)]
                forces.insert(0, [-sum(column) for column in zip(*forces)])
                for free in (False, True):
                    fixes = self.deformation_fixes(F)
                    loads = {}
                    if free:
                        del fixes[3, 2]
                        loads[3, 2] = p[2] / 6
                    text = model_text(self.TET, self.ELEMENTS, fixes, loads, 1500, 0.25,
                                      fractions=[0.25, 0.5, 0.75, 1], hyperelastic=True)
                    for options in ((), ("--direct",)):
                        with self.subTest(stretches=stretches, c=c, free=free, options=options):
                            nodes, elements, _, states, _ = self.solve_hyper(text, options)
                            if stretches == (1, 1, 1):
                                for value in elements[0]:
                                    self.assertAlmostEqual(value, 0, delta=1e-10)
                            else:
                                self.check_cauchy(elements[0], sigma)
                            self.assertAlmostEqual(states[1]["energy_J"], energy, delta=1e-8)
                            for key in ("min_J", "max_J"):
                                self.assertAlmostEqual(states[1][key], J, delta=1e-9)
                            for n, row in enumerate(nodes):
                                for axis in range(3):
                                    expected = forces[n][axis] - loads.get((n, axis), 0)
                                    self.assertAlmostEqual(row[6+axis], expected, delta=1e-7)
                            self.assertAlmostEqual(nodes[3][5], stretches[2] - 1, delta=1e-9)

    def test_oblique_rigid_rotations(self):
        angles = [math.radians(degrees) for degrees in range(5, 360, 5)]
        for c, s in [(-0.28, 0.96)] + [(math.cos(a), math.sin(a)) for a in angles]:
            fixes = self.deformation_fixes([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            text = model_text(self.TET, self.ELEMENTS, fixes, {}, 1500, 0.25, hyperelastic=True)
            with self.subTest(c=c, s=s):
                _, elements, _, states, _ = self.solve_hyper(text)
                self.assertLessEqual(max(map(abs, elements[0])), 1e-10)
                self.assertAlmostEqual(states[1]["energy_J"], 0, delta=1e-25)

    def test_small_skew_gradient_retains_quadratic_strain(self):
        # H_yx = -H_xy = a, J = 1 + a^2, lambda = mu. At these
        # amplitudes the O(a^2) relative correction is below 1e-15.
        for size, e, travel, energy, axial, transverse in (
                (2**24, 103079215104000, 0.125, 100, 1600 * 2**27, 1600),
                (1, 1500, 2**-27, 100 * 2**-108, 200 * 2**-54, 200 * 2**-81),
                (1e30, 1.5e300, 1e-140, 1e-291, 2e19, 2e-151)):
            points = [tuple(x * size for x in point) for point in self.TET]
            fixes = {(n, i): 0 for n in range(4) for i in range(3)}
            fixes[1, 1], fixes[2, 0] = travel, -travel
            text = model_text(points, self.ELEMENTS, fixes, {}, e, 0.25, hyperelastic=True)
            for options in ((), ("--direct",)):
                with self.subTest(size=size, options=options):
                    nodes, elements, info, states, _ = self.solve_hyper(text, options)
                    self.assertAlmostEqual(states[1]["energy_J"] / energy, 1, delta=1e-12)
                    self.assertAlmostEqual(nodes[1][6] / axial, 1, delta=1e-12)
                    self.assertAlmostEqual(nodes[1][7] / transverse, 1, delta=1e-12)
                    self.assertAlmostEqual(nodes[2][6] / transverse, -1, delta=1e-12)
                    self.assertAlmostEqual(elements[0][0] / (6 * axial / size**2), 1, delta=1e-12)
                    self.assertLessEqual(abs(info["equilibrium"][5]), 1e-12 * size * transverse)

    def test_skew_after_half_turn_and_quartic_stretch(self):
        # The planar block is [[d,-a],[a,d]]. Its squared stretch is
        # 1 + x. For d = 1 - a^2/2 the remaining x is exactly a^4/4.
        for half_turn, exponent in [(True, 27)] + [(False, n) for n in (26, 27, 28, 30)]:
            a = 2.0**-exponent
            if half_turn:
                size, e, diagonal, skew, x = 2**24, 103079215104000, -2, -a, a*a
            else:
                size, e, diagonal, skew, x = 2**40, 1.901475900342344e33, -a*a/2, a, a**4/4
            points = [tuple(v * size for v in point) for point in self.TET]
            fixes = {(n, i): 0 for n in range(4) for i in range(3)}
            fixes[1, 0] = fixes[2, 1] = diagonal * size
            fixes[1, 1], fixes[2, 0] = skew * size, -skew * size
            text = model_text(points, self.ELEMENTS, fixes, {}, e, 0.25, hyperelastic=True)
            mu = e / 2.5
            energy = mu * x*x * size**3 / 6
            axial = 2 * mu * x * size**2 / 6
            for options in ((), ("--direct",)):
                with self.subTest(half_turn=half_turn, exponent=exponent, options=options):
                    nodes, elements, _, states, _ = self.solve_hyper(text, options)
                    self.assertAlmostEqual(states[1]["energy_J"] / energy, 1, delta=1e-12)
                    self.assertAlmostEqual(nodes[1][6] / axial, 1 + diagonal, delta=1e-12)
                    self.assertAlmostEqual(nodes[1][7] / (axial * skew), 1, delta=1e-12)
                    for stress in elements[0][:2]:
                        self.assertAlmostEqual(stress / (2 * mu * x), 1, delta=1e-12)

    def test_symmetric_half_turn_has_zero_energy(self):
        fixes = self.deformation_fixes([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
        text = model_text(self.TET, self.ELEMENTS, fixes, {}, 1500, 0.25, hyperelastic=True)
        nodes, elements, _, states, _ = self.solve_hyper(text)
        self.assertEqual(states[1]["energy_J"], 0)
        self.assertEqual(states[1]["min_J"], 1)
        self.assertEqual(max(map(abs, elements[0])), 0)
        for row in nodes:
            self.assertEqual(max(map(abs, row[6:9])), 0)

    def test_reaction_survives_nominal_stress_underflow(self):
        nodes = [tuple(x * 1e165 for x in point) for point in self.TET]
        fixes = {(n, a): 0 for n in range(4) for a in range(3)}
        fixes[1, 0] = 1e35
        text = model_text(nodes, self.ELEMENTS, fixes, {}, 1e-200, 0.25, hyperelastic=True)
        rows, _, _, states, _ = self.solve_hyper(text)
        self.assertAlmostEqual(states[1]["energy_J"] / 1e34, 1, delta=1e-12)
        for i, expected in enumerate((0.2, 1/15, 1/15)):
            self.assertAlmostEqual(rows[i+1][6+i], expected, delta=1e-12)
            self.assertAlmostEqual(rows[0][6+i], -expected, delta=1e-12)

    def test_equilibrium_with_rescaled_force_and_modulus(self):
        fixes = {(n, a): 0 for n in range(4) for a in range(3) if (n, a) != (1, 0)}
        for e in (1000, 1e160):
            force = e * 1e-10
            text = model_text(self.TET, self.ELEMENTS, fixes, {(1, 0): force},
                              e, 0.25, hyperelastic=True)
            for options in ((), ("--direct",)):
                rows, _, _, _, _ = self.solve_hyper(text, options)
                self.assertAlmostEqual(rows[0][6] / force, -1, delta=1e-8)
                self.assertAlmostEqual(rows[1][3] / 5e-10, 1, delta=1e-8)

    def test_uniaxial_stretch_and_free_dof_equilibrium(self):
        # E = 1000, nu = 0: mu = 500, lambda = 0, F = diag(1.25, 1, 1).
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0,
                 (1, 0): 0.25, (1, 1): 0.0, (1, 2): 0.0,
                 (2, 2): 0.0}
        text = model_text(self.TET, self.ELEMENTS, fixes, {},
                          1000.0, 0.0, hyperelastic=True)
        F = [[1.25, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        _, _, W, J = hyper_reference(F, 1000.0, 0.0)
        for options in ((), ("--direct",)):
            with self.subTest(options=options, case="nu0"):
                nodes, elements, info, states, _ = self.solve_hyper(text, options)
                self.check_cauchy(elements[0], [[225.0, 0.0, 0.0],
                                                 [0.0, 0.0, 0.0],
                                                 [0.0, 0.0, 0.0]])
                self.close(elements[0][6], 225.0, 225.0, 1e-11)
                state = states[1.0]
                self.close(state["energy_J"], W * self.VOLUME, W * self.VOLUME, 1e-11)
                self.close(state["min_J"], 1.25, 1.25, 1e-12)
                self.close(state["max_J"], 1.25, 1.25, 1e-12)
                self.close(state["sum_rx_N"], 37.5, 37.5, 1e-11)
                for n, point in enumerate(self.TET):
                    self.close(nodes[n][3], 0.25 * point[0], 0.25, 1e-10)
                    self.close(nodes[n][4], 0.0, 0.25, 1e-10)
                    self.close(nodes[n][5], 0.0, 0.25, 1e-10)
                self.close(nodes[0][6], -37.5, 37.5, 1e-11)
                self.close(nodes[1][6], 37.5, 37.5, 1e-11)
                for n in range(4):
                    self.close(nodes[n][7], 0.0, 37.5, 1e-10)
                    self.close(nodes[n][8], 0.0, 37.5, 1e-10)
                for dof in range(3):
                    if (0, dof) not in fixes and (1, dof) not in fixes \
                            and (2, dof) not in fixes:
                        self.close(nodes[3][6 + dof], 0.0, 37.5, 1e-9)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, 37.5, 1e-9)

        # Free lateral contraction for E = 1000, nu = 0.3: solve the exact
        # uniaxial nominal-stress equation P_yy = P_zz = 0 independently.
        E, nu = 1000.0, 0.3
        mu = E / (2 * (1 + nu))
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        lam_x = 1.25
        lo, hi = 0.2, 2.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            value = mu * (mid - 1.0 / mid) + lam * math.log(lam_x * mid * mid) / mid
            if value > 0.0:
                hi = mid
            else:
                lo = mid
        lam_t = 0.5 * (lo + hi)
        F = [[lam_x, 0.0, 0.0], [0.0, lam_t, 0.0], [0.0, 0.0, lam_t]]
        _, sigma, W, J = hyper_reference(F, E, nu)
        self.assertLess(abs(sigma[1][1]), 1e-10 * abs(sigma[0][0]))
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0,
                 (1, 0): 0.25, (1, 1): 0.0, (1, 2): 0.0,
                 (2, 2): 0.0}
        text = model_text(self.TET, self.ELEMENTS, fixes, {},
                          E, nu, hyperelastic=True)
        results = []
        for options in ((), ("--direct",)):
            with self.subTest(options=options, case="lateral"):
                nodes, elements, info, states, _ = self.solve_hyper(text, options)
                results.append((nodes, elements))
                self.close(elements[0][0], sigma[0][0], abs(sigma[0][0]), 1e-9)
                self.close(elements[0][1], 0.0, abs(sigma[0][0]), 1e-9)
                self.close(elements[0][2], 0.0, abs(sigma[0][0]), 1e-9)
                state = states[1.0]
                self.close(state["energy_J"], W * self.VOLUME,
                           abs(W) * self.VOLUME, 1e-9)
                self.close(state["min_J"], J, J, 1e-10)
                self.close(state["max_J"], J, J, 1e-10)
                dom = abs(sigma[0][0]) * self.VOLUME
                self.close(abs(state["sum_rx_N"]),
                           abs(hyper_reference(F, E, nu)[0][0][0]) * self.VOLUME,
                           dom, 1e-9)
                # x on node 2 (index: 0-based 1) is the only driven support.
                self.close(nodes[1][3], 0.25, 0.25, 1e-10)
                self.close(nodes[1][4], 0.0, 0.25, 1e-10)
                self.close(nodes[1][5], 0.0, 0.25, 1e-10)
                self.close(nodes[2][4], lam_t - 1.0, abs(lam_t - 1.0), 1e-9)
                self.close(nodes[3][5], lam_t - 1.0, abs(lam_t - 1.0), 1e-9)
                self.close(nodes[2][3], 0.0, 0.25, 1e-9)
                self.close(nodes[3][3], 0.0, 0.25, 1e-9)
                self.close(nodes[3][4], 0.0, 0.25, 1e-9)
                free_scale = abs(sigma[0][0]) * self.VOLUME
                self.close(nodes[2][6], 0.0, free_scale, 1e-10)
                self.close(nodes[2][7], 0.0, free_scale, 1e-10)
                self.close(nodes[3][6], 0.0, free_scale, 1e-10)
                self.close(nodes[3][7], 0.0, free_scale, 1e-10)
                self.close(nodes[3][8], 0.0, free_scale, 1e-10)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, free_scale, 1e-9)
        for a, b in zip(results[0][0], results[1][0]):
            for x, y in zip(a[3:6], b[3:6]):
                self.close(y, x, 0.25, 1e-9)

    def test_simple_shear_and_isochoric_stretch(self):
        # Simple shear, E = 1000, nu = 0 (mu = 500): gamma = 0.5.
        fixes = self.deformation_fixes([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        text = model_text(self.TET, self.ELEMENTS, fixes, {},
                          1000.0, 0.0, hyperelastic=True)
        nodes, elements, info, states, _ = self.solve_hyper(text)
        # Cauchy stress has sigma_xx = mu gamma^2 = 125 Pa while P_xx = 0.
        sigma = [[125.0, 250.0, 0.0], [250.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self.check_cauchy(elements[0], sigma)
        self.close(elements[0][6],
                   math.sqrt(125.0 ** 2 + 3.0 * 250.0 ** 2),
                   math.sqrt(125.0 ** 2 + 3.0 * 250.0 ** 2), 1e-12)
        state = states[1.0]
        self.close(state["energy_J"], 62.5 * self.VOLUME, 62.5 * self.VOLUME, 1e-11)
        self.close(state["min_J"], 1.0, 1.0, 1e-12)
        self.close(state["max_J"], 1.0, 1.0, 1e-12)
        P = [[0.0, 250.0, 0.0], [250.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        # Reactions = V P grad(N), with the reference gradients of the unit tet.
        gradients = [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        for n, g in enumerate(gradients):
            want = [self.VOLUME * sum(P[a][j] * g[j] for j in range(3))
                    for a in range(3)]
            for a in range(3):
                self.close(nodes[n][6 + a], want[a], 250.0 * self.VOLUME / 300.0, 1e-10)
        for value in info["equilibrium"]:
            self.close(value, 0.0, 250.0 * self.VOLUME, 1e-9)

        # Isochoric diagonal stretch, E = 1000, nu = 0.25, J = 1.
        F = [[1.25, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 1.0]]
        _, sigma_ref, W_ref, J_ref = hyper_reference(F, 1000.0, 0.25)
        text = model_text(self.TET, self.ELEMENTS,
                          self.deformation_fixes(F), {}, 1000.0, 0.25,
                          hyperelastic=True)
        _, elements, info, states, _ = self.solve_hyper(text)
        self.check_cauchy(elements[0], sigma_ref)
        self.close(elements[0][0], 225.0, 225.0, 1e-11)
        self.close(elements[0][1], -144.0, 225.0, 1e-11)
        state = states[1.0]
        self.close(state["energy_J"], 40.5 * self.VOLUME, 40.5 * self.VOLUME, 1e-11)
        self.close(state["min_J"], 1.0, 1.0, 1e-12)
        self.close(state["max_J"], 1.0, 1.0, 1e-12)
        for value in info["equilibrium"]:
            self.close(value, 0.0, 225.0 * self.VOLUME, 1e-8)

    def test_affine_mesh_with_free_interior(self):
        nodes, elements = box(2, 2, 2, (1.0, 1.0, 1.0), 0.15)
        F = [[1.15, 0.12, -0.05], [-0.08, 0.95, 0.1], [0.04, -0.06, 1.08]]
        _, sigma_ref, W_ref, J_ref = hyper_reference(F, 1000.0, 0.3)
        boundary = {n for face, _ in boundary_faces(nodes, elements) for n in face}
        interior = [n for n in range(len(nodes)) if n not in boundary]
        self.assertEqual(len(interior), 1)
        fixes = {}
        for n in boundary:
            point = nodes[n]
            for a in range(3):
                fixes[(n, a)] = sum(F[a][b] * point[b] for b in range(3)) - point[a]
        text = model_text(nodes, elements, fixes, {}, 1000.0, 0.3,
                          hyperelastic=True)
        out, out_elements, info, states, _ = self.solve_hyper(text)
        expected = [sum(F[a][b] * nodes[interior[0]][b] for b in range(3))
                    - nodes[interior[0]][a] for a in range(3)]
        for got, want in zip(out[interior[0]][3:6], expected):
            self.close(got, want, 0.15, 1e-9)
        for row in out_elements:
            self.check_cauchy(row, sigma_ref)
        state = states[1.0]
        self.close(state["energy_J"], W_ref, W_ref, 1e-10)
        self.close(state["min_J"], J_ref, J_ref, 1e-11)
        self.close(state["max_J"], J_ref, J_ref, 1e-11)
        scale = max(map(abs, sigma_ref[0] + sigma_ref[1] + sigma_ref[2]))
        for value in out[interior[0]][6:9]:
            self.close(value, 0.0, scale, 1e-9)
        for value in info["equilibrium"]:
            self.close(value, 0.0, scale, 1e-8)

    def test_fraction_history_zero_cycle_and_quadratic_newton(self):
        # Displacement-controlled uniaxial stretch at nu = 0.
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0,
                 (1, 0): 0.25, (1, 1): 0.0, (1, 2): 0.0,
                 (2, 2): 0.0}
        base = model_text(self.TET, self.ELEMENTS, fixes, {},
                          1000.0, 0.0, hyperelastic=True)
        text = base + "fractions 0.5 1.0 0.0\n"
        nodes, elements, info, states, _ = self.solve_hyper(text)
        for fraction, lam in ((0.5, 1.125), (1.0, 1.25)):
            F = [[lam, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            _, _, W, J = hyper_reference(F, 1000.0, 0.0)
            state = states[fraction]
            self.close(state["energy_J"], W * self.VOLUME, W * self.VOLUME, 1e-11)
            self.close(state["min_J"], lam, lam, 1e-12)
            self.close(state["max_J"], lam, lam, 1e-12)
            self.close(state["sum_rx_N"], 500.0 * (lam - 1.0 / lam) * self.VOLUME,
                       37.5, 1e-11)
            self.assertEqual(state["newton"], 0)
        state0 = states[0.0]
        self.assertEqual(state0["energy_J"], 0.0)
        self.assertEqual(state0["min_J"], 1.0)
        self.assertEqual(state0["max_J"], 1.0)
        self.assertEqual(state0["sum_rx_N"], 0.0)
        for row in nodes:
            for value in row[3:9]:
                self.assertEqual(value, 0.0)
        for row in elements:
            for value in row:
                self.assertEqual(value, 0.0)
        self.assertEqual(info["iterations"], state0["newton"])
        self.assertEqual(info["residual"], state0["accepted"])

        # Free lateral contraction exercises Newton: the asymptotic residual
        # orders must be at least quadratic (>= 1.9).
        text = model_text(self.TET, self.ELEMENTS, fixes, {},
                          1000.0, 0.3, hyperelastic=True)
        _, _, info, states, _ = self.solve_hyper(text)
        residuals = [r for _, r in states[1.0]["iterations"] if r > 0.0]
        self.assertGreaterEqual(len(residuals), 4, residuals)
        orders = []
        for k in range(1, len(residuals) - 1):
            numerator = math.log(residuals[k + 1] / residuals[k])
            denominator = math.log(residuals[k] / residuals[k - 1])
            if denominator != 0.0 and residuals[k + 1] > 1e-15:
                orders.append(numerator / denominator)
        self.assertGreaterEqual(sum(1 for value in orders if value >= 1.9), 2, orders)
        self.assertGreaterEqual(info["iterations"], 3)
        self.assertEqual(info["iterations"], states[1.0]["newton"])
        self.assertEqual(info["residual"], states[1.0]["accepted"])

    def test_small_strain_matches_linear_and_energy_bounds(self):
        # At small load the hyperelastic path agrees with linear elasticity.
        fixes = {(0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0,
                 (1, 1): 0.0, (1, 2): 0.0, (2, 2): 0.0}
        forces = {(1, 0): 1e-6}
        linear = run(model_text(self.TET, self.ELEMENTS, fixes, forces,
                                1000.0, 0.3))
        self.assertEqual(linear.returncode, 0, linear.stderr)
        hn, he, _, states, _ = self.solve_hyper(
            model_text(self.TET, self.ELEMENTS, fixes, forces,
                       1000.0, 0.3, hyperelastic=True))
        ln, le, _ = parse(linear.stdout)
        for a, b in zip(hn, ln):
            for got, want in zip(a[3:6], b[3:6]):
                self.close(got, want, 6e-9, 1e-6)
        for a, b in zip(he, le):
            for got, want in zip(a[:6], b[:6]):
                self.close(got, want, 6e-6, 1e-6)
        self.assertGreater(states[1.0]["energy_J"], 0.0)

        # Extreme shear: the squared shear underflows in binary64, while the
        # energy keeps its separate exponent in Wide arithmetic.
        E, gamma = 1e300, 1e-170
        F = [[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        text = model_text(self.TET, self.ELEMENTS, self.deformation_fixes(F),
                          {}, E, 0.0, hyperelastic=True)
        _, elements, _, states, _ = self.solve_hyper(text)
        state = states[1.0]
        expected_energy = 2.5e-41 / 6.0
        self.close(state["energy_J"], expected_energy, expected_energy, 1e-12)
        self.close(state["min_J"], 1.0, 1.0, 1e-12)
        self.close(state["max_J"], 1.0, 1.0, 1e-12)
        # The shear stress mu * gamma = 5e299 * 1e-170 is 5e129 Pa.
        self.close(elements[0][3], 5e129, 5e129, 1e-12)


class HyperelasticRejections(Base):
    TET = Hyperelasticity.TET
    ELEMENTS = Hyperelasticity.ELEMENTS
    HELD = {(n, a): 0.0 for n in range(4) for a in range(3)}

    def refused_input(self, text, message):
        result = run(text)
        self.assertEqual((result.returncode, result.stdout), (2, ""), result.stderr)
        self.assertIn(message, result.stderr)

    def refused_solve(self, text, message):
        result = run(text)
        self.assertEqual((result.returncode, result.stdout), (1, ""), result.stderr)
        self.assertIn(message, result.stderr)

    def test_hyperelastic_statements_and_conflicts(self):
        base = model_text(self.TET, self.ELEMENTS, self.HELD, {}, 1000.0, 0.3)
        for text, message in (
            (base + "hyperelastic\nhyperelastic\n", "given twice"),
            (base + "hyperelastic 1\n", "expected: hyperelastic"),
            (base + "hyperelastic\nplastic 100 100\n",
             "'hyperelastic' cannot be combined with 'plastic'"),
            (base + "hyperelastic\nplastic_element 1 100 100\n",
             "'plastic_element' requires a 'plastic' line"),
            (model_text(self.TET, self.ELEMENTS, self.HELD, {}, 1000.0, 0.5,
                        hyperelastic=True), "nu must satisfy"),
        ):
            with self.subTest(message=message):
                self.refused_input(text, message)

    def test_unrepresentable_displacement_gradient(self):
        nodes = [tuple(x * 1e165 for x in point) for point in self.TET]
        for ux in (1e-165, 1e-157):
            fixes = dict(self.HELD)
            fixes[1, 0] = ux
            text = model_text(nodes, self.ELEMENTS, fixes, {}, 1, 0.25, hyperelastic=True)
            with self.subTest(ux=ux):
                self.refused_solve(text, "displacement gradient")

    def test_inversion_zero_determinant_and_range_refusal(self):
        # F_xx = 0 -> J = 0; F_xx = -1 -> J < 0. Both must fail cleanly.
        for final_x in (0.0, -1.0):
            fixes = Hyperelasticity().deformation_fixes(
                [[final_x, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            text = model_text(self.TET, self.ELEMENTS, fixes, {},
                              1000.0, 0.0, hyperelastic=True)
            with self.subTest(final_x=final_x):
                self.refused_solve(text, "non-positive determinant")
        for ux, uz in ((-1.0000000000000002, -0.9), (-1, -0.7)):
            fixes = dict(self.HELD)
            fixes[1, 0], fixes[2, 1], fixes[3, 2] = ux, -0.9, uz
            text = model_text(self.TET, self.ELEMENTS, fixes, {}, 1500, 0.25,
                              hyperelastic=True)
            with self.subTest(ux=ux, uz=uz):
                self.refused_solve(text, "non-positive determinant")
        # Extreme prescribed stretch overflows the nominal stress numerator.
        fixes = Hyperelasticity().deformation_fixes(
            [[11.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        text = model_text(self.TET, self.ELEMENTS, fixes, {},
                          1e308, 0.0, hyperelastic=True)
        self.refused_solve(text, "out of the finite f64 range")


class FrictionContact3D(Base):
    """Nodal unilateral Coulomb contact against the rigid plane z = 0.

    The apex node at (0, 0, 1) sits over a fixed base triangle in z = 0.
    Its shape gradient is (0, 0, 1), so the condensed stiffness at the
    contact node is diagonal: Kx = Ky = V G = 80 N/m and Kz = V (lambda + 2 mu)
    = 240 N/m for E = 1200 Pa, nu = 0.25 and V = 1/6. The plane is at
    z = z_node - gap, hence gap = 1 m puts it at z = 0.
    """
    E, NU, GAP = 1200.0, 0.25, 1.0
    KT, KN = 80.0, 240.0
    NODES = [(0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    ELEMENTS = [(0, 1, 2, 3)]
    FIXES = {(n, a): 0.0 for n in (1, 2, 3) for a in range(3)}

    def text(self, forces, fractions=None, frictions=None, fixes=None,
             nodes=None, elements=None, e=None, nu=None):
        if frictions is None:
            frictions = {0: (self.GAP, 0.5)}
        return model_text(
            self.NODES if nodes is None else nodes,
            self.ELEMENTS if elements is None else elements,
            self.FIXES if fixes is None else fixes, forces,
            self.E if e is None else e, self.NU if nu is None else nu,
            fractions=fractions, frictions=frictions)

    def solve_friction(self, text, options=()):
        result = run(text, options)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, elements, info = parse(result.stdout)
        diag = parse_friction_diagnostics(result.stderr)
        return out, elements, info, diag, result

    def contact_stiffness(self):
        columns = []
        for axis in range(3):
            u = [0.0] * 12
            u[axis] = 1.0
            columns.append(internal_forces(
                self.NODES, self.ELEMENTS, u, self.E, self.NU)[:3])
        return columns

    def test_analytic_contact_stiffness(self):
        columns = self.contact_stiffness()
        diagonal = (self.KT, self.KT, self.KN)
        for a in range(3):
            for b in range(3):
                want = diagonal[a] if a == b else 0.0
                self.assertLessEqual(abs(columns[a][b] - want),
                                     1e-10 * self.KN)

    def oracle_step(self, forces, mu, ref, gap=None, node=0):
        if gap is None:
            gap = self.GAP
        fx = forces.get((node, 0), 0.0)
        fy = forces.get((node, 1), 0.0)
        fz = forces.get((node, 2), 0.0)
        normal = max(0.0, -fz - self.KN * gap)
        if normal <= 0.0:
            ux, uy = fx / self.KT, fy / self.KT
            uz = fz / self.KN
            return {
                "status": "open", "N": 0.0, "Tx": 0.0, "Ty": 0.0,
                "ux": ux, "uy": uy, "uz": uz, "clearance": gap + uz,
                "slip_x": 0.0, "slip_y": 0.0, "slip_norm": 0.0,
                "dissipation": 0.0,
            }
        ref_x, ref_y = ref
        vx, vy = fx - self.KT * ref_x, fy - self.KT * ref_y
        magnitude = math.hypot(vx, vy)
        limit = mu * normal
        if magnitude <= limit:
            tx, ty = -vx, -vy
            ux, uy, uz = ref_x, ref_y, -gap
            slip_x = slip_y = slip_norm = dissipation = 0.0
            status = "stick"
        else:
            dir_x, dir_y = vx / magnitude, vy / magnitude
            tx, ty = -limit * dir_x, -limit * dir_y
            ux, uy, uz = (fx + tx) / self.KT, (fy + ty) / self.KT, -gap
            slip_x, slip_y = ux - ref_x, uy - ref_y
            slip_norm = math.hypot(slip_x, slip_y)
            dissipation = -(tx * slip_x + ty * slip_y)
            status = "slip"
        return {
            "status": status, "N": normal, "Tx": tx, "Ty": ty,
            "ux": ux, "uy": uy, "uz": uz, "clearance": gap + uz,
            "slip_x": slip_x, "slip_y": slip_y, "slip_norm": slip_norm,
            "dissipation": dissipation,
        }

    def check_node(self, row, want, mu):
        self.assertEqual(row["status"], want["status"])
        expected = {
            "normal_N": want["N"],
            "tangential_x_N": want["Tx"],
            "tangential_y_N": want["Ty"],
            "tangential_N": math.hypot(want["Tx"], want["Ty"]),
            "clearance_M": want["clearance"],
            "slip_x_M": want["slip_x"],
            "slip_y_M": want["slip_y"],
            "slip_M": want["slip_norm"],
            "dissipation_J": want["dissipation"],
        }
        for key, value in expected.items():
            self.assertLessEqual(abs(row[key] - value),
                                 1e-9 * max(1.0, abs(value)),
                                 f"{key}: got {row[key]!r}, want {value!r}")
        tangent = math.hypot(row["tangential_x_N"], row["tangential_y_N"])
        normal = row["normal_N"]
        self.assertLessEqual(
            tangent, mu * max(normal, 0.0) + row["force_tol_N"])
        work = (row["tangential_x_N"] * row["slip_x_M"]
                + row["tangential_y_N"] * row["slip_y_M"])
        self.assertLessEqual(abs(-work - row["dissipation_J"]),
                             1e-9 * max(1.0, row["dissipation_J"]))
        self.assertLessEqual(work, 1e-12 * max(1.0, abs(normal)))
        if row["status"] != "open":
            self.assertGreater(row["clearance_tol_M"], 0.0)
            self.assertGreater(row["tangential_tol_M"], 0.0)
            self.assertGreater(row["force_tol_N"], 0.0)

    def check_equilibrium(self, info, diag_step, forces):
        scale = max(1.0, sum(abs(v) for (node, _), v in forces.items()
                             if node == 0))
        for value in info["equilibrium"]:
            self.assertLessEqual(abs(value), 1e-9 * scale)
        for key in ("sum_rx_N", "sum_ry_N", "sum_rz_N",
                    "sum_fx_N", "sum_fy_N", "sum_fz_N",
                    "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
            self.assertLessEqual(abs(diag_step[key]), 1e-9 * scale)
        self.assertLessEqual(info["residual"], 1e-8)

    def test_prism_coupled_slips_and_lift_off(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0),
                  (0, 0, 1), (1, 0, 1), (0, 1, 1)]
        elements = [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)]
        fixes = {(n, a): 0 for n in (3, 4, 5) for a in range(3)}
        # Reference work from independent inversion of the nine-dof
        # stiffness and disk projection to a force update below 1e-11 N.
        cases = [
            (0.30, 0.35, [(300, -200), (100, -100), (300, 200)],
             [1, 0.5, 1], 0.233755430451),
            (0.20, 0.70, [(200, 200), (-100, -300), (-300, 200)],
             [1], 0.044010751280),
            (0.40, 0.70, [(-100, -100), (100, -200), (200, -200)],
             [0.25, 0.75, 0.25], 0.009006205064),
            (0.40, 0.50, [(100, 100), (200, 100), (0, -200)],
             [0.25, 1, 0.75], 0.004880473595),
            (0.45, 0.50, [(300, -200), (-100, 200), (0, -200)],
             [0.25, 0.5, 0.75, 1, 1, 0.75, 0.5, 0.25, 0, 1, 0.5, 1],
             0.122899246437),
        ]
        for nu, mu, loads, fractions, work in cases:
            forces = {(n, a): v for n, xy in enumerate(loads)
                      for a, v in enumerate((*xy, -400))}
            text = self.text(forces, fractions, {n: (1e-4, mu) for n in range(3)},
                             fixes, points, elements, 3e6, nu)
            for options in ((), ("--direct",)):
                with self.subTest(nu=nu, mu=mu, options=options):
                    _, _, _, diag, _ = self.solve_friction(text, options)
                    final = diag[len(fractions)]
                    self.assertAlmostEqual(final["cumulative_dissipation_J"], work, delta=1e-9)
                    if fractions[-1] == 0.25:
                        opened = final["nodes"][2]
                        self.assertEqual(opened["status"], "open")
                        self.assertEqual(opened["normal_N"], 0)
                        self.assertEqual(opened["tangential_N"], 0)
                        self.assertAlmostEqual(opened["clearance_M"], 1.23836742e-5, delta=1e-11)
                    if fractions[-1] == 0.75:
                        self.assertEqual(final["nodes"][3]["status"], "slip")
                        self.assertAlmostEqual(final["nodes"][3]["slip_M"], 6.2377e-10,
                                               delta=1e-13)

    def test_coupled_unloading_keeps_one_node_sticking(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1)]
        elements = [(0, 1, 2, 3), (1, 2, 3, 4)]
        fixes = {(n, a): 0 for n in (2, 3, 4) for a in range(3)}
        forces = {(0, 0): 120, (0, 1): 160, (0, 2): -400,
                  (1, 0): -200, (1, 2): -400}
        for mu in (0.29, 0.30, 0.31, 0.325):
            text = self.text(forces, [1, 0.5], {n: (1e-4, mu) for n in (0, 1)},
                             fixes, points, elements, 3e6, 0.45)
            for options in ((), ("--direct",)):
                with self.subTest(mu=mu, options=options):
                    _, _, _, diag, _ = self.solve_friction(text, options)
                    step = diag[2]
                    first, second = step["nodes"][1], step["nodes"][2]
                    self.assertEqual(first["status"], "stick")
                    self.assertEqual(second["status"], "slip")
                    self.assertAlmostEqual(second["tangential_N"],
                                           mu * second["normal_N"], delta=1e-7)
                    self.assertGreater(step["dissipation_J"], 0)
                    if mu == 0.30:
                        # Independent six-dof stiffness inversion and force
                        # projection to a fixed point (1e-12 N update).
                        self.assertAlmostEqual(first["normal_N"], 204.2991576, delta=2e-6)
                        self.assertAlmostEqual(second["normal_N"], 9.64951783, delta=2e-6)
                        self.assertAlmostEqual(step["dissipation_J"], 8.06404897e-5,
                                               delta=1e-11)

    def test_inclined_opposite_face_rotates_slip_direction(self):
        # The fixed face x+z=1 gives Kxx=Kzz=750, Kyy=500, Kxz=250.
        # Solve the sliding branch independently by bisecting the scalar
        # multiplier t in T = -t (u - u_previous), ||T|| = mu N.
        nodes = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 1)]
        fractions = [0.125, 0.25, 0.5, 1, 0.75, 0.5, 0.375, 0]
        forces = {(0, 0): 120, (0, 1): 160, (0, 2): -400}
        px = py = work = 0.0
        for step, f in enumerate(fractions, 1):
            fx, fy, fz = 120*f, 160*f, -400*f
            x, y, z = (3*fx-fz)/2000, fy/500, (3*fz-fx)/2000
            n = tx = ty = 0.0
            status = "open"
            if z < -0.1:
                z, x, y = -0.1, px, py
                n = 250*x + 750*z - fz
                tx, ty = 750*x + 250*z - fx, 500*y - fy
                status = "stick"
                if math.hypot(tx, ty) > n/4:
                    status = "slip"
                    lo, hi = 0.0, 1e12
                    for _ in range(110):
                        t = (lo + hi)/2
                        dx = (fx - 250*z - 750*px)/(750+t)
                        dy = (fy - 500*py)/(500+t)
                        x, y = px + dx, py + dy
                        n = 250*x + 750*z - fz
                        tx, ty = -t*dx, -t*dy
                        if math.hypot(tx, ty) < n/4:
                            lo = t
                        else:
                            hi = t
                    self.assertAlmostEqual(math.hypot(tx, ty), n/4, delta=1e-10)
                    work -= tx*dx + ty*dy
            px, py = x, y
            text = self.text(forces, fractions[:step], {0: (0.1, 0.25)},
                             nodes=nodes, e=3000, nu=0)
            for options in ((), ("--direct",)):
                with self.subTest(step=step, options=options):
                    out, _, _, diag, _ = self.solve_friction(text, options)
                    row = diag[step]["nodes"][1]
                    self.assertEqual(row["status"], status)
                    for got, want in zip(out[0][3:6], (x, y, z)):
                        self.assertAlmostEqual(got, want, delta=1e-8)
                    for key, want in (("normal_N", n), ("tangential_x_N", tx),
                                      ("tangential_y_N", ty)):
                        self.assertAlmostEqual(row[key], want, delta=2e-6)
                    self.assertAlmostEqual(diag[step]["cumulative_dissipation_J"],
                                           work, delta=1e-6)

    def test_analytic_oblique_slip_uses_euclidean_disk(self):
        forces = {(0, 0): 600.0, (0, 1): 800.0, (0, 2): -1000.0}
        want = self.oracle_step(forces, 0.5, (0.0, 0.0))
        self.assertEqual(want["status"], "slip")
        self.assertAlmostEqual(want["N"], 760.0, delta=1e-12)
        self.assertAlmostEqual(math.hypot(want["Tx"], want["Ty"]), 380.0,
                               delta=1e-12)
        self.assertAlmostEqual(want["dissipation"], 2945.0, delta=1e-12)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                out, _, info, diag, _ = self.solve_friction(
                    self.text(forces), options)
                row = diag[1]["nodes"][1]
                self.check_node(row, want, 0.5)
                # Both tangential components are nonzero and the force lies
                # on the Euclidean disk, not on the corners of a square box.
                self.assertNotEqual(row["tangential_x_N"], 0.0)
                self.assertNotEqual(row["tangential_y_N"], 0.0)
                self.assertLessEqual(
                    abs(math.hypot(row["tangential_x_N"],
                                   row["tangential_y_N"])
                        - 380.0), 1e-8)
                self.assertEqual((diag[1]["active"], diag[1]["open"],
                                  diag[1]["stick"], diag[1]["slip_count"]),
                                 (1, 0, 0, 1))
                self.assertAlmostEqual(diag[1]["cumulative_dissipation_J"],
                                       2945.0, delta=1e-8)
                for got, expected in zip(out[0][3:6],
                                         (want["ux"], want["uy"], want["uz"])):
                    self.assertLessEqual(abs(got - expected),
                                         1e-9 * max(1.0, abs(expected)))
                self.assertLessEqual(
                    diag[1]["max_penetration_M"], 1e-8)
                self.check_equilibrium(info, diag[1], forces)

    def test_oblique_unloading_stick_and_reversed_slip(self):
        forces = {(0, 0): 600.0, (0, 1): 800.0, (0, 2): -1000.0}
        fractions = [1.0, 0.5, 0.25]
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                out, _, info, diag, _ = self.solve_friction(
                    self.text(forces, fractions=fractions), options)
                ref = (0.0, 0.0)
                cumulative = 0.0
                statuses = []
                for step, fraction in enumerate(fractions, start=1):
                    scaled = {key: value * fraction
                              for key, value in forces.items()}
                    want = self.oracle_step(scaled, 0.5, ref)
                    statuses.append(want["status"])
                    cumulative += want["dissipation"]
                    row = diag[step]["nodes"][1]
                    self.check_node(row, want, 0.5)
                    self.assertAlmostEqual(
                        diag[step]["cumulative_dissipation_J"], cumulative,
                        delta=1e-8 * max(1.0, cumulative))
                    if want["status"] != "stick":
                        ref = (want["ux"], want["uy"])
                self.assertEqual(statuses, ["slip", "stick", "slip"])
                self.assertGreater(diag[1]["nodes"][1]["slip_x_M"], 0.0)
                self.assertGreater(diag[1]["nodes"][1]["slip_y_M"], 0.0)
                self.assertEqual(diag[2]["nodes"][1]["slip_x_M"], 0.0)
                self.assertEqual(diag[2]["nodes"][1]["slip_y_M"], 0.0)
                self.assertEqual(diag[2]["dissipation_J"], 0.0)
                self.assertLess(diag[3]["nodes"][1]["slip_x_M"], 0.0)
                self.assertLess(diag[3]["nodes"][1]["slip_y_M"], 0.0)
                self.assertAlmostEqual(
                    diag[3]["nodes"][1]["tangential_x_N"], 3.0, delta=1e-8)
                self.assertAlmostEqual(
                    diag[3]["nodes"][1]["tangential_y_N"], 4.0, delta=1e-8)
                self.assertAlmostEqual(cumulative, 2967.8125, delta=1e-8)
                last = {key: value * 0.25 for key, value in forces.items()}
                final = self.oracle_step(last, 0.5, (4.65, 6.2))
                self.assertAlmostEqual(final["ux"], 1.9125, delta=1e-12)
                self.assertAlmostEqual(final["uy"], 2.55, delta=1e-12)
                for got, expected in zip(out[0][3:6],
                                         (final["ux"], final["uy"], final["uz"])):
                    self.assertLessEqual(abs(got - expected),
                                         1e-9 * max(1.0, abs(expected)))
                self.check_equilibrium(info, diag[3], forces)

    def test_opening_and_reclosure_from_open_position(self):
        forces = {(0, 0): 600.0, (0, 1): 800.0, (0, 2): -1000.0}
        fractions = [1.0, 0.2, 1.0]
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                out, _, info, diag, _ = self.solve_friction(
                    self.text(forces, fractions=fractions), options)
                ref = (0.0, 0.0)
                cumulative = 0.0
                statuses = []
                for step, fraction in enumerate(fractions, start=1):
                    scaled = {key: value * fraction
                              for key, value in forces.items()}
                    want = self.oracle_step(scaled, 0.5, ref)
                    statuses.append(want["status"])
                    cumulative += want["dissipation"]
                    row = diag[step]["nodes"][1]
                    self.check_node(row, want, 0.5)
                    self.assertAlmostEqual(
                        diag[step]["cumulative_dissipation_J"], cumulative,
                        delta=1e-8 * max(1.0, cumulative))
                    if want["status"] != "stick":
                        ref = (want["ux"], want["uy"])
                self.assertEqual(statuses, ["slip", "open", "slip"])
                opened = diag[2]["nodes"][1]
                self.assertEqual(opened["normal_N"], 0.0)
                self.assertEqual(opened["tangential_x_N"], 0.0)
                self.assertEqual(opened["tangential_y_N"], 0.0)
                self.assertAlmostEqual(opened["clearance_M"], 1.0 / 6.0,
                                       delta=1e-10)
                self.assertAlmostEqual(diag[2]["dissipation_J"], 0.0,
                                       delta=1e-12)
                self.assertAlmostEqual(diag[2]["cumulative_dissipation_J"],
                                       2945.0, delta=1e-8)
                self.assertAlmostEqual(
                    diag[3]["nodes"][1]["slip_x_M"], 3.15, delta=1e-8)
                self.assertAlmostEqual(
                    diag[3]["nodes"][1]["slip_y_M"], 4.2, delta=1e-8)
                self.assertAlmostEqual(diag[3]["dissipation_J"], 1995.0,
                                       delta=1e-7)
                self.assertAlmostEqual(cumulative, 4940.0, delta=1e-8)
                for got, expected in zip(
                        out[0][3:6],
                        (4.65, 6.2, -1.0)):
                    self.assertLessEqual(abs(got - expected),
                                         1e-9 * max(1.0, abs(expected)))
                self.check_equilibrium(info, diag[3], forces)

    def test_rotations_around_z_are_isotropic(self):
        forces = {(0, 0): 600.0, (0, 1): 800.0, (0, 2): -1000.0}
        base = self.oracle_step(forces, 0.5, (0.0, 0.0))
        angles = (math.pi / 2.0, math.atan2(0.8, 0.6), -0.7)
        for angle in angles:
            c, s = math.cos(angle), math.sin(angle)
            rotated_nodes = [(c * x - s * y, s * x + c * y, z)
                             for x, y, z in self.NODES]
            rotated_forces = {
                (0, 0): c * 600.0 - s * 800.0,
                (0, 1): s * 600.0 + c * 800.0,
                (0, 2): -1000.0,
            }
            want = self.oracle_step(rotated_forces, 0.5, (0.0, 0.0))
            self.assertEqual(want["status"], "slip")
            self.assertAlmostEqual(want["N"], base["N"], delta=1e-10)
            self.assertAlmostEqual(want["dissipation"], base["dissipation"],
                                   delta=1e-8)
            self.assertAlmostEqual(
                math.hypot(want["Tx"], want["Ty"]), 380.0, delta=1e-10)
            for options in ((), ("--direct",)):
                with self.subTest(angle=angle, options=options):
                    out, _, info, diag, _ = self.solve_friction(
                        self.text(rotated_forces, nodes=rotated_nodes),
                        options)
                    row = diag[1]["nodes"][1]
                    self.check_node(row, want, 0.5)
                    rotated_ux = c * base["ux"] - s * base["uy"]
                    rotated_uy = s * base["ux"] + c * base["uy"]
                    for got, expected in zip(
                            out[0][3:6],
                            (rotated_ux, rotated_uy, base["uz"])):
                        self.assertLessEqual(abs(got - expected),
                                             1e-8 * max(1.0, abs(expected)))
                    self.check_equilibrium(info, diag[1], rotated_forces)

    def test_open_contact_preserves_elastic_field(self):
        forces = {(0, 0): 600.0, (0, 1): 800.0, (0, 2): -1000.0}
        linear = run(self.text(forces, frictions={}))
        self.assertEqual(linear.returncode, 0, linear.stderr)
        linear_out, linear_elements, _ = parse(linear.stdout)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                out, elements, info, diag, _ = self.solve_friction(
                    self.text(forces, frictions={0: (100.0, 0.5)}), options)
                row = diag[1]["nodes"][1]
                self.assertEqual(row["status"], "open")
                self.assertEqual(row["normal_N"], 0.0)
                self.assertEqual(row["tangential_x_N"], 0.0)
                self.assertEqual(row["tangential_y_N"], 0.0)
                self.assertAlmostEqual(row["clearance_M"], 100.0 - 1000.0 / 240.0,
                                       delta=1e-9)
                self.assertAlmostEqual(diag[1]["dissipation_J"], 0.0,
                                       delta=1e-12)
                for a, b in zip(out, linear_out):
                    for x, y in zip(a[3:6], b[3:6]):
                        self.assertLessEqual(abs(x - y),
                                             1e-8 * max(1.0, abs(y)))
                for a, b in zip(elements, linear_elements):
                    for x, y in zip(a[:6], b[:6]):
                        self.assertLessEqual(abs(x - y),
                                             1e-7 * max(1.0, abs(y)))
                self.check_equilibrium(info, diag[1], forces)

    def test_multiple_candidates_with_one_open_node(self):
        nodes = self.NODES + [(10.0 + x, 10.0 + y, z)
                              for x, y, z in self.NODES]
        elements = [(0, 1, 2, 3), (4, 5, 6, 7)]
        fixes = {(n, a): 0.0 for n in (1, 2, 3, 5, 6, 7) for a in range(3)}
        forces = {
            (0, 0): 600.0, (0, 1): 800.0, (0, 2): -1000.0,
            (4, 0): -120.0, (4, 1): 160.0, (4, 2): -200.0,
        }
        frictions = {0: (1.0, 0.5), 4: (1.0, 0.5)}
        want_a = self.oracle_step(forces, 0.5, (0.0, 0.0), node=0)
        want_b = self.oracle_step(forces, 0.5, (0.0, 0.0), node=4)
        self.assertEqual(want_a["status"], "slip")
        self.assertEqual(want_b["status"], "open")
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                text = self.text(forces, frictions=frictions,
                                 fixes=fixes, nodes=nodes, elements=elements)
                out, _, info, diag, _ = self.solve_friction(text, options)
                self.check_node(diag[1]["nodes"][1], want_a, 0.5)
                self.check_node(diag[1]["nodes"][5], want_b, 0.5)
                self.assertEqual(
                    (diag[1]["active"], diag[1]["open"], diag[1]["stick"],
                     diag[1]["slip_count"]), (1, 1, 0, 1))
                self.assertAlmostEqual(diag[1]["dissipation_J"], 2945.0,
                                       delta=1e-8)
                for node, want in ((0, want_a), (4, want_b)):
                    for got, expected in zip(
                            out[node][3:6],
                            (want["ux"], want["uy"], want["uz"])):
                        self.assertLessEqual(abs(got - expected),
                                             1e-8 * max(1.0, abs(expected)))
                scale = sum(abs(v) for (node, _), v in forces.items())
                for value in info["equilibrium"]:
                    self.assertLessEqual(abs(value), 1e-9 * scale)
                self.assertLessEqual(info["residual"], 1e-8)

    def test_invalid_friction_inputs_are_refused(self):
        forces = {(0, 2): -100.0}
        base = self.text(forces)
        good = run(base)
        self.assertEqual(good.returncode, 0, good.stderr)
        friction_line = "friction 1 1.0 0.5"
        self.assertIn(friction_line, base)
        cases = [
            (base.replace(friction_line,
                          friction_line + "\nfriction 1 0.1 0.2"),
             "given twice"),
            (base.replace(friction_line, "friction 1 -0.1 0.5"),
             "gap must be non-negative"),
            (base.replace(friction_line, "friction 1 1.0 -0.5"),
             "mu must be non-negative"),
            (base.replace(friction_line, "friction 1 1 0.5 0.1"),
             "expected: friction NODE GAP_M MU"),
            (base.replace(friction_line, "friction x 1 0.5"),
             "not a positive integer"),
            (base.replace(friction_line, "friction 9 1 0.5"),
             "node 9 does not exist"),
            (base.replace(friction_line, "friction 1 nan 0.5"),
             "not finite"),
            (base + "hyperelastic\n",
             "cannot be combined with 'hyperelastic'"),
            (base + "plastic 100 10\n",
             "cannot be combined with 'plastic'"),
        ]
        for axis in "xyz":
            fixed = dict(self.FIXES)
            fixed[(0, "xyz".index(axis))] = 0.0
            cases.append((self.text(forces, fixes=fixed),
                          "friction node 1 cannot have a 'fix'"))
        many = self.text(forces, frictions={})
        many += "".join(f"friction {i} 1 0.5\n" for i in range(1, 130))
        cases.append((many, "more than 128 friction nodes"))
        for text, message in cases:
            with self.subTest(message=message):
                result = run(text)
                self.assertEqual((result.returncode, result.stdout), (2, ""),
                                 result.stderr)
                self.assertIn(message, result.stderr)


class TranslatedSupports(Base):
    """A translation shared by the supports strains nothing: the stresses of
    the linear solve must be those of the same model left in place."""

    def test_tiny_loads_on_a_bar_shifted_far(self):
        nodes, elements = box(5, 1, 1, (5.0, 1.0, 1.0))
        ends = {(n, 0): 0.0 for n, p in enumerate(nodes) if p[0] in (0.0, 5.0)}
        sides = {(n, a): 0.0 for n in range(len(nodes)) for a in (1, 2)}
        load = 2 ** -51
        forces = {(n, 0): load if p[0] == 1.0 else -load
                  for n, p in enumerate(nodes) if p[0] in (1.0, 4.0)}
        for options in ((), ("--direct",)):
            for fractions in (None, [0.5, 1.0]):
                with self.subTest(options=options, fractions=fractions):
                    outputs = []
                    for shift in (0.0, 1.0625):
                        fixes = dict(sides)
                        fixes.update({key: shift for key in ends})
                        result = run(model_text(nodes, elements, fixes, forces, 2.0, 0.0,
                                                fractions=fractions), options)
                        self.assertEqual(result.returncode, 0, result.stderr[-400:])
                        outputs.append(parse(result.stdout)[1])
                    self.assertEqual(outputs[1], outputs[0])
                    self.assertTrue(any(row[0] < 0.0 for row in outputs[0]))


    def test_a_strain_below_the_resolution_of_the_translation(self):
        # Three corners at x = 1 and a load of 2^-58 on the fourth: with E = 6
        # the stiffness of the unit tetrahedron along x is 1, so sxx = E F.
        nodes = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        load = 2.0 ** -58
        fixes = {(n, 0): 1.0 for n in (0, 2, 3)}
        fixes.update({(n, a): 0.0 for n in range(4) for a in (1, 2)})
        text = model_text(nodes, [(0, 1, 2, 3)], fixes, {(1, 0): load}, 6.0, 0.0)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                out, elements, _ = parse(result.stdout)
                self.assertEqual(elements[0], [6 * load, 0.0, 0.0, 0.0, 0.0, 0.0, 6 * load])
                self.assertEqual([row[3] for row in out], [1.0] * 4)

    def test_load_fractions_scale_the_supports_after_the_translation(self):
        # Supports q + t, every sum exact, q unequal: at any fraction the
        # element and fraction lines must be those of the supports q.
        nodes, elements = box(2, 1, 1, (2.0, 1.0, 1.0))
        held = {(n, a) for n, p in enumerate(nodes) for a in range(3) if p[a] == 0.0}
        held.add((len(nodes) - 1, 0))
        e = 2.0 ** 36
        for shift, unit in ((1.5000000000000004, 2.0 ** -52), (1000.0, 2.0 ** -20),
                            (-1000.0, 2.0 ** -20)):
            step = math.copysign(unit, shift)
            # Zero at one support of each axis at least, so that q keeps its place.
            supports = {key: step * (i % 3) for i, key in enumerate(sorted(held, key=lambda k: k[::-1]))}
            moved = {key: v + shift for key, v in supports.items()}
            free = [(n, a) for n in range(len(nodes)) for a in range(3) if (n, a) not in held]
            forces = {key: e * unit * (1 if i % 2 else -1) / 8 for i, key in enumerate(free[::3])}
            for thermal in (False, True):
                heat = (f"expansion {unit!r} 0.0\n" + "".join(
                    f"temperature {i + 1} {p[0] + 1.0!r}\n" for i, p in enumerate(nodes))
                    if thermal else "")
                for fractions in ((0.3,), (0.75,), (1.0, 0.3), (0.3, 0.75, 0.0)):
                    for options in ((), ("--direct",)):
                        with self.subTest(shift=shift, thermal=thermal,
                                          fractions=fractions, options=options):
                            outputs = []
                            for fixes in (supports, moved):
                                text = model_text(nodes, elements, fixes, forces, e, 0.25,
                                                  fractions=fractions)
                                result = run(text + heat, options)
                                self.assertEqual(result.returncode, 0, result.stderr[-400:])
                                outputs.append(
                                    [line for line in result.stdout.splitlines()
                                     if line.startswith("element ")]
                                    + [line for line in result.stderr.splitlines()
                                       if line.startswith("# fraction")])
                            self.assertEqual(outputs[1], outputs[0])
                            if fractions[-1]:
                                self.assertNotEqual(float(outputs[0][0].split()[2]), 0.0)


class ByteIdentity(unittest.TestCase):
    """Linear models must keep the exact stdout bytes recorded from a pristine
    build of base commit 6f5c29c. The golden files live in golden/ next to
    this test and were produced from git archive 6f5c29c built in a temporary
    directory. They contain no path, timing or thread count, so the comparison
    is deterministic and invokes no git history."""

    GOLDEN = ROOT / "tests" / "golden"

    def test_linear_models_match_recorded_golden_outputs(self):
        for name, text, options in golden_models():
            with self.subTest(model=name):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                expected = (self.GOLDEN / f"{name}.stdout").read_bytes()
                self.assertEqual(result.stdout.encode(), expected)


class Elastoplasticity(Base):
    def solve_plastic(self, text, options=()):
        result = run(text, options)
        self.assertEqual(result.returncode, 0, result.stderr)
        out, elements, info = parse(result.stdout)
        return out, elements, info, result

    def test_uniaxial_traction_cube_displacement_control(self):
        E, sy, H, peak = Fraction(100e9), Fraction(100e6), Fraction(25e9), Fraction(35, 10000)
        fractions = [Fraction("0.5"), Fraction("1.0"), Fraction("0.4"), Fraction("0.0")]
        history = uniaxial_strain_series(E, 0, sy, H, peak, fractions)
        self.assertEqual([float(h[0]) for h in history],
                         [1.15e8, 1.5e8, -6e7, -1.6e8])
        self.assertEqual([float(h[2]) for h in history], [6e-4, 2e-3, 2e-3, 1.6e-3])
        self.assertEqual([float(h[3]) for h in history], [-3e-4, -1e-3, -1e-3, -8e-4])
        # Lateral total strain uses the elastic Poisson part plus plastic lateral.
        history_nu = uniaxial_strain_series(E, Fraction(3, 10), sy, H, peak, fractions)
        self.assertEqual([float(h[3]) for h in history_nu], [-3e-4, -1e-3, -1e-3, -8e-4])
        for nu, reference in ((0.0, history), (0.3, history_nu)):
            for k in range(1, len(fractions) + 1):
                prefix = [float(f) for f in fractions[:k]]
                text = uniaxial_cube_text(nu, prefix)
                out, elements, info, result = self.solve_plastic(text)
                diag = parse_fraction_diagnostics(result.stderr)
                for f in prefix:
                    self.assertIn(float(f), diag)
                    self.assertEqual(diag[float(f)]["newton"] >= 0, True)
                    self.assertLessEqual(diag[float(f)]["accepted"], 1e-8)
                stress, p, eps_p, eps_p_lat, total, lateral = map(float, reference[k - 1])
                level = max(abs(stress), 1.0)
                fraction = float(fractions[k - 1])
                expected_u = float(peak) * fraction
                right = [row for row in out if abs(row[0] - 1.0) < 1e-9]
                left = [row for row in out if abs(row[0]) < 1e-9]
                self.assertTrue(right and left)
                for row in right:
                    self.close(row[3], expected_u, max(abs(expected_u), 1e-12), 1e-7)
                for row in left:
                    self.close(row[3], 0.0, max(abs(expected_u), 1e-12), 1e-7)
                for el in elements:
                    self.close(el[0], stress, level, 1e-6)
                    for component in (1, 2, 3, 4, 5):
                        self.close(el[component], 0.0, level, 1e-6)
                    self.close(el[6], abs(stress), level, 1e-6)
                    axial_strain = expected_u
                    recovered = axial_strain - el[0] / float(E)
                    self.close(recovered, eps_p, max(abs(eps_p), 1e-6), 1e-6)
                for coordinate, axis in ((1, 4), (2, 5)):
                    face = [row for row in out if abs(row[coordinate] - 1.0) < 1e-9]
                    measured = sum(row[axis] for row in face) / len(face)
                    self.close(measured, lateral, max(abs(lateral), 1e-6), 1e-6)
                    plastic_lateral = measured - (-nu * stress / float(E))
                    self.close(plastic_lateral, eps_p_lat, max(abs(eps_p_lat), 1e-6), 1e-6)
                reaction = sum(row[6] for row in left)
                self.close(reaction, -stress, level, 1e-6)
                for value in info["equilibrium"]:
                    self.close(value, 0.0, level, 1e-6)
                self.assertLessEqual(info["residual"], 1e-8)

    def test_pure_shear_and_equibiaxial_3d_yield(self):
        # Fully prescribed affine fields on a unit cube: every element has the
        # same constant strain, so the local law is checked through the binary.
        nodes, elements = box(1, 1, 1, (1.0, 1.0, 1.0))
        E, nu, sy, H = 1000.0, 0.3, 100.0, 100.0
        G = E / (2.0 * (1.0 + nu))
        p = 0.02
        tau = (sy + H * p) / math.sqrt(3.0)
        gamma = tau / G + math.sqrt(3.0) * p
        fixes = {(n, 0): gamma * y for n, (x, y, z) in enumerate(nodes)}
        fixes.update({(n, 1): 0.0 for n in range(len(nodes))})
        fixes.update({(n, 2): 0.0 for n in range(len(nodes))})
        text = model_text(nodes, elements, fixes, {}, E, nu,
                          plastic=(sy, H), fractions=[1.0])
        out, out_elements, info, result = self.solve_plastic(text)
        self.assertGreaterEqual(parse_fraction_diagnostics(result.stderr)[1.0]["newton"], 0)
        for el in out_elements:
            self.close(el[0], 0.0, tau, 1e-9)
            self.close(el[1], 0.0, tau, 1e-9)
            self.close(el[2], 0.0, tau, 1e-9)
            self.close(el[3], tau, tau, 1e-7)
            self.close(el[4], 0.0, tau, 1e-9)
            self.close(el[5], 0.0, tau, 1e-9)
            self.close(el[6], sy + H * p, sy + H * p, 1e-7)
            plastic_shear = gamma - el[3] / G
            self.close(plastic_shear, math.sqrt(3.0) * p, p, 1e-6)
        # Equibiaxial tension (s, s, 0): q = s, flow (1/2, 1/2, -1).
        E, nu, sy, H = 1000.0, 0.3, 120.0, 80.0
        p = 0.03
        s = sy + H * p
        exx = s * (1.0 - nu) / E + p / 2.0
        eyy = exx
        ezz = -2.0 * nu * s / E - p
        fixes = {}
        for n, (x, y, z) in enumerate(nodes):
            fixes[(n, 0)] = exx * x
            fixes[(n, 1)] = eyy * y
            fixes[(n, 2)] = ezz * z
        text = model_text(nodes, elements, fixes, {}, E, nu,
                          plastic=(sy, H), fractions=[1.0])
        out, out_elements, info, result = self.solve_plastic(text)
        for el in out_elements:
            self.close(el[0], s, s, 1e-7)
            self.close(el[1], s, s, 1e-7)
            self.close(el[2], 0.0, s, 1e-7)
            for component in (3, 4, 5):
                self.close(el[component], 0.0, s, 1e-7)
            self.close(el[6], s, s, 1e-7)
            plastic_zz = ezz - (-2.0 * nu * s / E)
            self.close(plastic_zz, -p, p, 1e-6)

    def test_per_element_plastic_override(self):
        # Two disconnected unit tetrahedra, every dof prescribed to the same
        # affine uniaxial strain exx = 0.002, nu = 0. Element 1 follows the
        # global law sy = 100 MPa; element 2 has sy = 300 MPa and stays elastic.
        E, nu, strain = 100e9, 0.0, 0.002
        tet = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        nodes = tet + [(x + 3.0, y, z) for x, y, z in tet]
        elements = [(0, 1, 2, 3), (4, 5, 6, 7)]
        p_a = (E * strain - 100e6) / (E + 25e9)
        lateral_a = -p_a / 2.0
        fixes = {}
        for n, (x, y, z) in enumerate(nodes):
            if n < 4:
                fixes[(n, 0)] = strain * x
                fixes[(n, 1)] = lateral_a * y
                fixes[(n, 2)] = lateral_a * z
            else:
                fixes[(n, 0)] = strain * (x - 3.0)
                fixes[(n, 1)] = 0.0
                fixes[(n, 2)] = 0.0
        text = model_text(nodes, elements, fixes, {}, E, nu,
                          plastic=(100e6, 25e9),
                          plastic_elements={1: (300e6, 25e9)})
        out, out_elements, info, result = self.solve_plastic(text)
        self.assertEqual(len(out_elements), 2)
        expected = [1.2e8, 2.0e8]
        for el, stress in zip(out_elements, expected):
            self.close(el[0], stress, stress, 1e-7)
            for component in (1, 2, 3, 4, 5):
                self.close(el[component], 0.0, stress, 1e-6)
            self.close(el[6], abs(stress), stress, 1e-7)
            recovered = strain - el[0] / E
            self.close(recovered, max(0.0, strain - stress / E),
                       max(abs(strain - stress / E), 1e-8), 1e-6)

    def test_newton_quadratic_convergence(self):
        # Clamped 3D block in displacement control, prescribed z at the tip,
        # fraction 1.0, yielding part of the mesh. Residuals come from stderr.
        nodes, elements = box(3, 2, 2, (1.0, 0.5, 0.5), distort=0.2)
        fixes = {(n, a): 0.0 for n, p in enumerate(nodes)
                 if abs(p[0]) < 1e-12 for a in range(3)}
        for n, (x, y, z) in enumerate(nodes):
            if abs(x - 1.0) < 1e-12:
                fixes[(n, 2)] = -0.15 * 0.5
        text = model_text(nodes, elements, fixes, {}, 210e9, 0.3,
                          plastic=(80e6, 50e9), fractions=[1.0])
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        residuals = [value for _, value in
                     parse_fraction_diagnostics(result.stderr)[1.0]["iterations"]]
        usable = [value for value in residuals if value > 1e-15]
        self.assertGreaterEqual(len(usable), 5, residuals)
        orders = []
        for k in range(1, len(usable) - 1):
            e0, e1, e2 = usable[k - 1], usable[k], usable[k + 1]
            if e0 > e1 > e2 > 0.0:
                orders.append(math.log(e1 / e2) / math.log(e0 / e1))
        self.assertGreaterEqual(len(orders), 3, residuals)
        strong = sum(1 for value in orders[-3:] if value >= 1.9)
        self.assertEqual(strong, 3, orders)

    def test_solver_line_reports_accepted_newton_residual(self):
        text = uniaxial_cube_text(0.3, [0.7])
        out, elements, info, result = self.solve_plastic(text)
        accepted = parse_fraction_diagnostics(result.stderr)[0.7]["accepted"]
        self.assertGreater(accepted, 0.0)
        self.assertEqual(info["residual"], accepted)

    def test_perfect_plasticity_force_control_fails_cleanly(self):
        E, nu, sy = 100e9, 0.3, 100e6
        nodes, elements = box(2, 2, 2, (1.0, 1.0, 1.0))
        traction = traction_forces(nodes, elements, (2.0 * sy, 0.0, 0.0, 0.0, 0.0, 0.0))
        forces = {k: v for k, v in traction.items() if nodes[k[0]][0] == 1.0}
        fixes = {(n, 0): 0.0 for n, p in enumerate(nodes) if p[0] == 0.0}
        for n, (x, y, z) in enumerate(nodes):
            if abs(y) < 1e-12:
                fixes[(n, 1)] = 0.0
            if abs(z) < 1e-12:
                fixes[(n, 2)] = 0.0
        text = model_text(nodes, elements, fixes, forces, E, nu,
                          plastic=(sy, 0.0), fractions=[1.0])
        result = run(text)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("fraction 1.0", result.stderr)
        self.assertIn("iteration", result.stderr)
        # Displacement control on the same perfectly plastic law converges.
        text = uniaxial_cube_text(0.3, [1.0], nx=2, distort=0.0, e=E, sy=sy,
                                  hardening=0.0, peak=5e-3)
        out, out_elements, info, result = self.solve_plastic(text)
        for el in out_elements:
            self.close(el[0], sy, sy, 1e-6)
            for component in (1, 2, 3, 4, 5):
                self.close(el[component], 0.0, sy, 1e-6)
            self.close(el[6], sy, sy, 1e-6)
            recovered = 5e-3 - el[0] / E
            self.close(recovered, 5e-3 - sy / E, 5e-3 - sy / E, 1e-6)

    def test_small_load_beside_dominant_stress_is_not_lost(self):
        # A genuine load far below a dominant stress component must still be
        # equilibrated. An acceptance floor once scaled with the element
        # stress magnitude and swallowed exactly this load as roundoff
        # (review be617a27): one tet, axial 150 MPa past yield beside a
        # 1e-8 N shear load on the only free dof, converged in zero
        # corrections with the whole load left as the free reaction.
        nodes = [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (0.0, 2.0, 0.0), (0.0, 1.0, 1.0)]
        forces = {(2, 0): 1e-08}

        def fixes(axial, shift=0.0):
            moved = [(x + shift, y + shift, z + shift) for x, y, z in nodes]
            table = {(0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0,
                     (1, 0): axial, (1, 1): 0.0, (1, 2): 0.0,
                     (2, 1): -0.001, (2, 2): 0.0,
                     (3, 0): 0.0, (3, 1): 0.0, (3, 2): -0.001}
            return moved, table

        def one_tet(axial, plastic, shift=0.0):
            moved, table = fixes(axial, shift)
            return model_text(moved, [(0, 1, 2, 3)], table, forces,
                              e=1e11, nu=0.0,
                              plastic=(1e8, 2.5e10) if plastic else None,
                              fractions=[1.0])

        # Below yield the plastic run solves the same linear problem as the
        # elastic reference: the shear response must match it exactly and the
        # free reaction must vanish.
        _, ref_el, _, _ = self.solve_plastic(one_tet(0.0009, False))
        out, el, info, result = self.solve_plastic(one_tet(0.0009, True))
        self.assertGreaterEqual(info["iterations"], 1, result.stderr)
        self.assertLessEqual(abs(out[2][6]), 1e-15)  # free dof equilibrated
        self.assertLessEqual(abs(el[0][3] - ref_el[0][3]),
                             1e-12 * abs(ref_el[0][3]) + 1e-24)

        # Past yield the axial stress sits on the hardening plateau; the
        # small shear must still produce a response instead of vanishing.
        for shift in (0.0, -1.0):
            with self.subTest(shift=shift):
                out, el, info, result = self.solve_plastic(one_tet(0.0035, True, shift))
                self.assertGreaterEqual(info["iterations"], 1, result.stderr)
                self.assertLessEqual(abs(out[2][6]), 1e-15)
                self.assertGreater(abs(el[0][3]), 1e-9)  # sxy responds

    def test_small_load_beside_equilibrated_shared_load_is_not_lost(self):
        # Counter-review c25f5b9b: when another free dof of the same
        # connected component carries an already equilibrated 25 MN load,
        # a component-wide rounding allowance swallowed the whole 1e-8 N
        # shear load and reported convergence with zero corrections. The
        # acceptance is per dof, so the big dof's terms cannot loosen the
        # small dof's bound. Models verbatim from the review.
        def shared(fracs):
            return ("material 100000000000.0 0.0\n"
                    "plastic 100000000.0 25000000000.0\n"
                    "node 1 0 1 0\n"
                    "node 2 1 1 0\n"
                    "node 3 0 2 0\n"
                    "node 4 0 1 1\n"
                    "element 1 1 2 3 4\n"
                    "fix 1 x 0.0\n"
                    "fix 1 y 0.0\n"
                    "fix 1 z -0.0035\n"
                    "fix 2 x -0.001\n"
                    "fix 2 y 0.0\n"
                    "fix 2 z -0.0035\n"
                    "fix 3 y -0.001\n"
                    "fix 3 z -0.0035\n"
                    "fix 4 x 0.0\n"
                    "fix 4 y 0.0\n"
                    "force 4 z 25000000\n"
                    "force 3 x 1e-08\n"
                    f"fractions {fracs}\n")

        for fracs in ("1.0", "0 1.0"):
            with self.subTest(fractions=fracs):
                result = run(shared(fracs))
                self.assertEqual(result.returncode, 0, result.stderr)
                rows, el, info = parse(result.stdout)
                self.assertGreaterEqual(info["iterations"], 1, result.stderr)
                # The free small dof is equilibrated and the shear responds.
                self.assertLessEqual(abs(rows[2][6]), 1e-15)
                self.assertGreater(abs(el[0][3]), 1e-9)

    def test_prescribed_transverse_shear_imbalance_is_resolved(self):
        # Review round 3: a small prescribed transverse displacement creates
        # a genuine shear imbalance on a force-free dof far below any
        # worst-case rounding bound, yet its response is exactly computable.
        # Magnitude-based noise classification once accepted zero corrections
        # and lost the whole response. The chase must run and recover
        # ux = -3.6e-16 m with the shear exactly cancelled.
        text = ("material 100000000000.0 0.0\n"
                "plastic 100000000.0 25000000000.0\n"
                "node 1 0 1 0\n"
                "node 2 1 1 0\n"
                "node 3 0 2 0\n"
                "node 4 0 1 1\n"
                "element 1 1 2 3 4\n"
                "fix 1 x 0.0\n"
                "fix 1 y 0.0\n"
                "fix 1 z 0.0\n"
                "fix 2 x 0.0035\n"
                "fix 2 y 3.6e-16\n"
                "fix 2 z 0.0\n"
                "fix 3 y -0.001\n"
                "fix 3 z 0.0\n"
                "fix 4 x 0.0\n"
                "fix 4 y 0.0\n"
                "fix 4 z -0.001\n"
                "fractions 1.0\n")
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, el, info = parse(result.stdout)
        self.assertGreaterEqual(info["iterations"], 1, result.stderr)
        self.assertAlmostEqual(rows[2][3], -3.6e-16, delta=1e-29)
        self.assertAlmostEqual(rows[2][6], 0.0, delta=1e-15)  # free reaction
        self.assertAlmostEqual(el[0][3], 0.0, delta=1e-9)     # shear cancelled

    def test_genuine_component_beside_stalled_component_is_resolved(self):
        # Review round 4: a disconnected component whose lateral residual
        # cannot decrease must not veto the steps resolving another
        # component's genuine prescribed-displacement-driven shear. The
        # step criterion is a progress-gated sum over components; the
        # stalled one stops gating after three consecutive failures.
        text = ("material 100000000000.0 0.0\n"
                "plastic 100000000.0 25000000000.0\n"
                "node 1 0 1 0\n"
                "node 2 1 1 0\n"
                "node 3 0 2 0\n"
                "node 4 0 1 1\n"
                "element 1 1 2 3 4\n"
                "fix 1 x 0.0\n"
                "fix 1 y 0.0010000000000000007\n"
                "fix 1 z 0.0\n"
                "fix 2 x 0.0035000000000000022\n"
                "fix 2 y 0.0010000000000000007\n"
                "fix 2 z 0.0\n"
                "fix 3 x 0.0\n"
                "fix 3 z 0.0\n"
                "fix 4 x 0.0\n"
                "fix 4 y 0.0010000000000000007\n"
                "fix 4 z -0.001\n"
                "node 5 3 1 0\n"
                "node 6 4 1 0\n"
                "node 7 3 2 0\n"
                "node 8 3 1 1\n"
                "element 2 5 6 7 8\n"
                "fix 5 x 0.0\n"
                "fix 5 y 0.0\n"
                "fix 5 z 0.0\n"
                "fix 6 x 0.0035\n"
                "fix 6 y 3.6e-16\n"
                "fix 6 z 0.0\n"
                "fix 7 y -0.001\n"
                "fix 7 z 0.0\n"
                "fix 8 x 0.0\n"
                "fix 8 y 0.0\n"
                "fix 8 z -0.001\n"
                "fractions 1.0\n")
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, el, info = parse(result.stdout)
        self.assertAlmostEqual(rows[6][3], -3.6e-16, delta=1e-29)
        self.assertAlmostEqual(rows[6][6], 0.0, delta=1e-15)  # free reaction
        self.assertAlmostEqual(el[1][3], 0.0, delta=1e-9)      # shear cancelled

    def test_slow_genuine_chase_and_noise_neighbor_converge(self):
        # Review round 5: any relative or progress-gated step criterion is
        # hostage to a component whose share over its own tiny residual is
        # one, and a slow genuine chase was misread as a stall. The step
        # criterion is the absolute free-residual norm: noise is absolutely
        # negligible, a slow chase decreases it at every step. The slow
        # single-element case (H = 1 GPa) must land on its exact ux, alone
        # and beside a noise-stalled neighbor.
        solo = ("material 100000000000.0 0.0\n"
                "plastic 100000000.0 1000000000.0\n"
                "node 1 0 1 0\n"
                "node 2 1 1 0\n"
                "node 3 0 2 0\n"
                "node 4 0 1 1\n"
                "element 1 1 2 3 4\n"
                "fix 1 x 0.0\n"
                "fix 1 y 0.0\n"
                "fix 1 z 0.0\n"
                "fix 2 x 0.001\n"
                "fix 2 y 0.008\n"
                "fix 2 z 0.0\n"
                "fix 3 y 0.0\n"
                "fix 3 z 0.0\n"
                "fix 4 x 0.0\n"
                "fix 4 y 0.0\n"
                "fix 4 z 0.0\n"
                "fractions 1.0\n")
        result = run(solo)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, el, info = parse(result.stdout)
        self.assertAlmostEqual(rows[2][3], -0.008, delta=1e-15)
        self.assertAlmostEqual(rows[2][6], 0.0, delta=1e-15)

        both = ("material 100000000000.0 0.0\n"
                "plastic 100000000.0 25000000000.0\n"
                "node 1 0 1 0\n"
                "node 2 1 1 0\n"
                "node 3 0 2 0\n"
                "node 4 0 1 1\n"
                "element 1 1 2 3 4\n"
                "fix 1 x 0.0\n"
                "fix 1 y 0.000999999999999976\n"
                "fix 1 z 0.0\n"
                "fix 2 x 0.003499999999999916\n"
                "fix 2 y 0.000999999999999976\n"
                "fix 2 z 0.0\n"
                "fix 3 x 0.0\n"
                "fix 3 z 0.0\n"
                "fix 4 x 0.0\n"
                "fix 4 y 0.000999999999999976\n"
                "fix 4 z -0.001\n"
                "node 5 3 1 0\n"
                "node 6 4 1 0\n"
                "node 7 3 2 0\n"
                "node 8 3 1 1\n"
                "element 2 5 6 7 8\n"
                "fix 5 x 0.0\n"
                "fix 5 y 0.0\n"
                "fix 5 z 0.0\n"
                "fix 6 x 0.0035\n"
                "fix 6 y 0.001\n"
                "fix 6 z 0.0\n"
                "fix 7 y -0.001\n"
                "fix 7 z 0.0\n"
                "fix 8 x 0.0\n"
                "fix 8 y 0.0\n"
                "fix 8 z -0.001\n"
                "fractions 1.0\n")
        result = run(both)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, el, info = parse(result.stdout)
        self.assertAlmostEqual(rows[6][3], -0.001, delta=1e-15)
        self.assertAlmostEqual(rows[6][6], 0.0, delta=1e-15)

    def test_shear_resolved_when_roundoff_moves_to_another_equation(self):
        # The full correction resolves ux3 as uz4 crosses the primary
        # tolerance. Counting unsatisfied equations misses this progress.
        for uy, ux in ((0.0010000000000000002, 0.0035),
                       (0.0010000000000000007, 0.0035000000000000005)):
            uz = 0.0009999999999999996
            nodes = [(0, 1, 0), (1, 1, 0), (0, 2, 0), (0, 1, 1)]
            for shift, force, expected in ((1e-22, 0, 1e-22), (0, 1e-12, 3.6e-22)):
                fixes = {(0, 0): shift, (0, 1): uy, (0, 2): uz,
                         (1, 0): ux, (1, 1): uy, (1, 2): uz,
                         (2, 2): uz, (3, 0): shift, (3, 1): uy}
                text = model_text(nodes, [(0, 1, 2, 3)], fixes,
                                  {(2, 0): force} if force else {}, 1e11, 0.0,
                                  plastic=(1e8, 2.5e10), fractions=[1.0])
                for options in ((), ("--direct",)):
                    with self.subTest(uy=uy, force=force, options=options):
                        result = run(text, options)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        rows, _, info = parse(result.stdout)
                        self.assertAlmostEqual(rows[2][3], expected, delta=1e-34)
                        self.assertGreater(info["iterations"], 0)

    def test_plastic_unloading_balance_is_translation_invariant(self):
        # Uniaxial strain 0.00349, reverse yield on unloading, then reload.
        # With supports on y=0 only tiny shear terms enter the z moment.
        for y in (0, 1):
            nodes = [(0, y, 0), (1, y, 0), (0, y + 1, 0), (0, y, 1)]
            fixes = {(0, 0): 1e-5, (0, 1): 0, (1, 0): 0.0035, (1, 1): 0,
                     (0, 2): 0, (1, 2): 0, (2, 2): 0, (3, 0): 1e-5, (3, 1): 0}
            for path, stress in (([1, 0], -159.68e6), ([1, 0, 1], 165.608e6)):
                text = model_text(nodes, [(0, 1, 2, 3)], fixes, {}, 1e11, 0.0,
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
        prescribed = """material 100000000000.0 0.0
plastic 100000000.0 25000000000.0
node 1 0 1 0
node 2 1 1 0
node 3 0 2 0
node 4 0 1 1
element 1 1 2 3 4
fix 1 x 1e-22
fix 1 y 0.0010000000000000007
fix 1 z 0.0
fix 2 x 0.0035000000000000022
fix 2 y 0.0010000000000000007
fix 2 z 0.0
fix 3 z 0.0
fix 4 x 1e-22
fix 4 y 0.0010000000000000007
fix 4 z -0.001
"""
        forced = prescribed.replace("x 1e-22", "x 0") + "force 3 x 1e-12\n"
        for text, expected in ((prescribed, 1e-22), (forced, 3.6e-22)):
            for options in ((), ("--direct",)):
                with self.subTest(expected=expected, options=options):
                    result = run(text + "fractions 1.0\n", options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows, _, info = parse(result.stdout)
                    self.assertAlmostEqual(rows[2][3], expected, delta=1e-34)
                    self.assertGreater(info["iterations"], 0)

    def test_converged_component_does_not_block_plastic_shear(self):
        # The translated first element fluctuates at roundoff while the
        # second crosses yield. Zero shear requires ux = -uy at its tip.
        text = """material 100000000000.0 0.0
plastic 100000000.0 1000000000.0
node 1 0 1 0
node 2 1 1 0
node 3 0 2 0
node 4 0 1 1
element 1 1 2 3 4
fix 1 x 0.0328125
fix 1 y 0.0
fix 1 z 0.0
fix 2 x 0.0328125
fix 2 y 4.687500000003155e-06
fix 2 z 0.0
fix 3 y 0
fix 3 z 0.0
fix 4 x 0.0328125
fix 4 y 0.0
fix 4 z 0
node 5 3 1 0
node 6 4 1 0
node 7 3 2 0
node 8 3 1 1
element 2 5 6 7 8
fix 5 x 0.0
fix 5 y 0.0
fix 5 z 0.0
fix 6 x 0.001
fix 6 y 0.008
fix 6 z 0.0
fix 7 y 0.0
fix 7 z 0.0
fix 8 x 0.0
fix 8 y 0.0
fix 8 z 0.0
fractions 1.0
"""
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows, _, info = parse(result.stdout)
                self.assertAlmostEqual(rows[6][3], -0.008, delta=1e-15)
                self.assertLess(info["iterations"], 50)
                trace = [int(x) for x in re.findall(r": iteration (\d+) residual_norm", result.stderr)]
                self.assertEqual(trace, list(range(info["iterations"] + 1)))

    def test_genuine_action_below_neighbor_noise_is_resolved(self):
        # Review round 6: a genuine action can sit absolutely below a
        # neighbor component's rounding residual. No global step scale can
        # see it; the step criterion is per component - improve, or be at
        # your own evaluation noise - so the neighbor never vetoes it.
        # Prescribed transverse displacement and force-controlled variants.
        prescribed = ("material 100000000000.0 0.0\n"
                      "plastic 100000000.0 25000000000.0\n"
                      "node 1 0 1 0\n"
                      "node 2 1 1 0\n"
                      "node 3 0 2 0\n"
                      "node 4 0 1 1\n"
                      "element 1 1 2 3 4\n"
                      "fix 1 x 0.0\n"
                      "fix 1 y 0.0010000000000000007\n"
                      "fix 1 z 0.0\n"
                      "fix 2 x 0.0035000000000000022\n"
                      "fix 2 y 0.0010000000000000007\n"
                      "fix 2 z 0.0\n"
                      "fix 3 x 0.0\n"
                      "fix 3 z 0.0\n"
                      "fix 4 x 0.0\n"
                      "fix 4 y 0.0010000000000000007\n"
                      "fix 4 z -0.001\n"
                      "node 5 3 1 0\n"
                      "node 6 4 1 0\n"
                      "node 7 3 2 0\n"
                      "node 8 3 1 1\n"
                      "element 2 5 6 7 8\n"
                      "fix 5 x 0.0\n"
                      "fix 5 y 0.0\n"
                      "fix 5 z 0.0\n"
                      "fix 6 x 0.0035\n"
                      "fix 6 y 1e-22\n"
                      "fix 6 z 0.0\n"
                      "fix 7 y -0.001\n"
                      "fix 7 z 0.0\n"
                      "fix 8 x 0.0\n"
                      "fix 8 y 0.0\n"
                      "fix 8 z -0.001\n"
                      "fractions 1.0\n")
        result = run(prescribed)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, el, info = parse(result.stdout)
        self.assertAlmostEqual(rows[6][3], -1e-22, delta=1e-35)
        self.assertAlmostEqual(rows[6][6], 0.0, delta=1e-15)

        forced = prescribed.replace("fix 6 y 1e-22\n", "fix 6 y 0.0\n")
        forced = forced.replace("fix 7 y -0.001\n", "fix 7 y -0.001\nforce 7 x 1e-12\n")
        result = run(forced)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows, el, info = parse(result.stdout)
        self.assertAlmostEqual(rows[6][3], 3.6e-22, delta=1e-34)
        self.assertAlmostEqual(rows[6][6], 0.0, delta=1e-15)

    def test_near_noise_neighbor_physical_response_is_unit_invariant(self):
        # End-to-end physical invariance of the two-tet near-noise-neighbor
        # cases (slow chase and tiny prescribed/forced action), run in m/Pa
        # and mm/MPa. This checks only observable success and physical outputs:
        # it does not prove that stalled_at_noise ran and does not guarantee
        # detection of the old noise-floor defect, which dedicated Blood tests
        # cover directly.
        nodes = [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (0.0, 2.0, 0.0), (0.0, 1.0, 1.0),
                 (3.0, 1.0, 0.0), (4.0, 1.0, 0.0), (3.0, 2.0, 0.0), (3.0, 1.0, 1.0)]
        elements = [(0, 1, 2, 3), (4, 5, 6, 7)]

        def fixes(y1, x1, y2):
            return {
                (0, 0): 0.0, (0, 1): y1, (0, 2): 0.0,
                (1, 0): x1, (1, 1): y1, (1, 2): 0.0,
                (2, 0): 0.0, (2, 2): 0.0,
                (3, 0): 0.0, (3, 1): y1, (3, 2): -0.001,
                (4, 0): 0.0, (4, 1): 0.0, (4, 2): 0.0,
                (5, 0): 0.0035, (5, 1): y2, (5, 2): 0.0,
                (6, 1): -0.001, (6, 2): 0.0,
                (7, 0): 0.0, (7, 1): 0.0, (7, 2): -0.001,
            }

        cases = (
            ("slow_chase", 0.000999999999999976, 0.003499999999999916, 0.001,
             {}, -0.001, 1e-15),
            ("tiny_prescribed", 0.0010000000000000007, 0.0035000000000000022, 1e-22,
             {}, -1e-22, 1e-35),
            ("tiny_forced", 0.0010000000000000007, 0.0035000000000000022, 0.0,
             {(6, 0): 1e-12}, 3.6e-22, 1e-34),
        )
        units = (("m/Pa", 1.0, 1.0), ("mm/MPa", 1000.0, 1e6))
        for label, y1, x1, y2, forces, expected, delta in cases:
            measured = {}
            for name, length_scale, stress_divisor in units:
                with self.subTest(case=label, units=name):
                    scaled_nodes = [tuple(length_scale * v for v in p) for p in nodes]
                    table = {key: length_scale * value
                             for key, value in fixes(y1, x1, y2).items()}
                    text = model_text(
                        scaled_nodes, elements, table, forces,
                        e=1e11 / stress_divisor, nu=0.0,
                        plastic=(1e8 / stress_divisor, 2.5e10 / stress_divisor),
                        fractions=[1.0])
                    result = run(text)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows, out_elements, info = parse(result.stdout)
                    self.assertEqual([len(row) for row in rows], [9] * len(nodes))
                    self.assertEqual([len(row) for row in out_elements], [7] * len(elements))
                    self.assertEqual(len(info["equilibrium"]), 6)
                    self.assertAlmostEqual(rows[6][3] / length_scale, expected, delta=delta)
                    self.assertAlmostEqual(rows[6][6], 0.0, delta=1e-15)
                    measured[name] = (rows, out_elements, info)
            if len(measured) != len(units):
                continue
            base_rows, base_elements, base_info = measured["m/Pa"]
            mm_rows, mm_elements, mm_info = measured["mm/MPa"]
            with self.subTest(case=label):
                self.assertEqual(len(base_rows), len(nodes))
                self.assertEqual(len(mm_rows), len(nodes))
                self.assertEqual([len(row) for row in base_rows], [9] * len(nodes))
                self.assertEqual([len(row) for row in mm_rows], [9] * len(nodes))
                self.assertEqual(len(base_elements), len(elements))
                self.assertEqual(len(mm_elements), len(elements))
                self.assertEqual([len(row) for row in base_elements], [7] * len(elements))
                self.assertEqual([len(row) for row in mm_elements], [7] * len(elements))
                self.assertEqual(len(base_info["equilibrium"]), 6)
                self.assertEqual(len(mm_info["equilibrium"]), 6)
                disp_scale = max(abs(value) for row in base_rows for value in row[3:6])
                self.assertGreater(disp_scale, 0.0)
                # 1e-12 of the displacement scale stays above binary64 rounding
                # and accepted noise-limited offsets while checking the move.
                disp_tol = 1e-12 * disp_scale
                self.assertLessEqual(
                    abs(mm_rows[2][4] / 1000.0 - base_rows[2][4]), disp_tol)
                self.assertAlmostEqual(mm_rows[6][3] / 1000.0, base_rows[6][3], delta=delta)
                force_scale = max(abs(value) for row in base_rows for value in row[6:9])
                self.assertGreater(force_scale, 0.0)
                # Forces stay in N in both systems. 1e-12 of the force scale
                # covers binary64 rounding and the accepted free-dof noise
                # imbalance, including rows[2][7], without masking O(1) changes.
                force_tol = 1e-12 * force_scale
                for base_row, mm_row in zip(base_rows, mm_rows):
                    for column in (6, 7, 8):
                        self.assertLessEqual(
                            abs(mm_row[column] - base_row[column]), force_tol)
                for base_row, mm_row in zip(base_elements, mm_elements):
                    level = max(abs(value) for value in base_row)
                    self.assertGreater(level, 0.0)
                    # Stress components compare against their element scale,
                    # not a 1 Pa floor: 1e-9*level covers rounding and accepted
                    # noise offsets of near-zero components while checking the
                    # O(1e8 Pa) stresses to 1e-9 relative.
                    for base_value, mm_value in zip(base_row, mm_row):
                        self.assertLessEqual(
                            abs(mm_value * 1e6 - base_value), 1e-9 * level)
                coord_scale = max(abs(value) for row in base_rows for value in row[0:3])
                for index, (base_eq, mm_eq) in enumerate(
                        zip(base_info["equilibrium"], mm_info["equilibrium"])):
                    factor = 1.0 if index < 3 else 1e-3
                    scale = force_scale if index < 3 else force_scale * coord_scale
                    self.assertLessEqual(abs(mm_eq * factor - base_eq), 1e-12 * scale)

    def test_plastic_direct_and_threads_agree(self):
        text = uniaxial_cube_text(0.3, [0.5, 1.0, 0.4, 0.0])
        cg = run(text)
        direct = run(text, ("--direct",))
        self.assertEqual(cg.returncode, 0, cg.stderr)
        self.assertEqual(direct.returncode, 0, direct.stderr)
        cg_nodes, cg_elements, _ = parse(cg.stdout)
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
            threaded = subprocess.run([str(BINARY), str(path)], capture_output=True,
                                      text=True, timeout=120, env=env)
        self.assertEqual(threaded.returncode, 0, threaded.stderr)
        self.assertEqual(threaded.stdout, cg.stdout)
        self.assertEqual(threaded.stderr, cg.stderr)

    def test_linear_fractions_final_output_is_byte_identical(self):
        nodes, elements = box(4, 2, 2, (2.0, 0.3, 0.2), distort=0.2)
        fixes = {(n, a): 0.0 for n, p in enumerate(nodes)
                 if abs(p[0]) < 1e-12 for a in range(3)}
        tip = len(nodes) - 1
        forces = {(tip, 0): 300.0, (tip, 1): 150.0, (tip, 2): -1000.0}
        base = model_text(nodes, elements, fixes, forces, 210e9, 0.3)
        single = run(base)
        sequenced = run(base + "fractions 0.5 1.0\n")
        self.assertEqual(single.returncode, 0, single.stderr)
        self.assertEqual(single.stderr, "")
        self.assertEqual(sequenced.returncode, 0, sequenced.stderr)
        self.assertEqual(single.stdout, sequenced.stdout)
        diag = parse_fraction_diagnostics(sequenced.stderr)
        self.assertEqual(set(diag), {0.5, 1.0})
        self.assertTrue(all(item["newton"] == 0 for item in diag.values()))
        half = run(base + "fractions 0.5\n")
        self.assertEqual(half.returncode, 0, half.stderr)
        full_nodes, full_elements, _ = parse(single.stdout)
        half_nodes, half_elements, _ = parse(half.stdout)
        for a, b in zip(full_nodes, half_nodes):
            for x, y in zip(a[3:7], b[3:7]):
                self.close(y, 0.5 * x, max(abs(x), 1.0), 1e-7)
        for a, b in zip(full_elements, half_elements):
            for x, y in zip(a[:7], b[:7]):
                self.close(y, 0.5 * x, max(abs(x), 1.0), 1e-7)


class PlasticRejections(Base):
    TET = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    HELD = {(n, a): 0.0 for n in range(4) for a in range(3)}

    def refused(self, text, message):
        result = run(text)
        self.assertEqual((result.returncode, result.stdout), (2, ""), result.stderr)
        self.assertIn(message, result.stderr)

    def test_plastic_statement_rejections(self):
        base = model_text(self.TET, [(0, 1, 2, 3)], self.HELD, {}, 1000.0, 0.3)
        good = base + "plastic 100 100\nfractions 0.5 1\n"
        result = run(good)
        self.assertEqual(result.returncode, 0, result.stderr)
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
                self.refused(text, message)


class PlasticStateOutput(unittest.TestCase):
    FLAG = "--plastic-state"
    HEADER = "# element id sxx_Pa syy_Pa szz_Pa sxy_Pa syz_Pa szx_Pa von_mises_Pa"
    EXTRA = " epxx_p epyy_p epzz_p gxy_p gyz_p gzx_p p"
    TET = [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]
    SY = 80e6 * math.sqrt(3)

    def shear(self, plane=0, fractions=None, heterogeneous=False):
        nodes = self.TET.copy()
        elements = [(0, 1, 2, 3)]
        overrides = {}
        if heterogeneous:
            nodes.append((0., 0., -1.))
            elements.append((0, 2, 1, 4))
            overrides[1] = (10 * self.SY, 24e9)
        i, j = STRAINS[3 + plane]
        fixes = {(n, a): 0.004 * x[j] if a == i else 0.
                 for n, x in enumerate(nodes) for a in range(3)}
        return model_text(nodes, elements, fixes, {}, 200e9, 0.25,
                          plastic=(self.SY, 0.), plastic_elements=overrides,
                          fractions=fractions)

    def solved(self, text, options):
        result = run(text, options)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def vector(self, actual, expected, atol):
        self.assertEqual(len(actual), len(expected))
        for value, target in zip(actual, expected):
            self.assertAlmostEqual(value, target, delta=atol + 1e-8 * abs(target))

    def test_default_and_extended_records(self):
        text = self.shear(heterogeneous=True)
        plain = self.solved(text, ())
        extended = self.solved(text, (self.FLAG,))
        self.assertEqual(plain.stderr, extended.stderr)
        self.assertIn(self.HEADER + "\n", plain.stdout)
        self.assertIn(self.HEADER + self.EXTRA + "\n", extended.stdout)
        original = plain.stdout.splitlines(keepends=True)
        enriched = extended.stdout.splitlines(keepends=True)
        self.assertEqual(len(original), len(enriched))
        self.assertEqual(sum(row.startswith("element ") for row in original), 2)
        for old, new in zip(original, enriched):
            if old.startswith("element "):
                self.assertEqual(len(old.split()[2:]), 7)
                self.assertEqual(len(new.split()[2:]), 14)
                self.assertTrue(new.startswith(old.rstrip("\n") + " "))
            elif not old.startswith("# element "):
                self.assertEqual(old, new)

    def test_requires_plastic(self):
        held = {(n, a): 0. for n in range(3) for a in range(3)}
        base = model_text(self.TET, [(0, 1, 2, 3)], held, {})
        thermal = "expansion 1e-5 20\n" + "".join(
            f"temperature {i} 30\n" for i in range(1, 5))
        for extra in ("", "hyperelastic\n", "friction 4 0 0.3\n", thermal):
            with self.subTest(extra=extra):
                result = run(base + extra, (self.FLAG,))
                self.assertEqual((result.returncode, result.stdout), (2, ""))
                self.assertEqual(result.stderr, "solid: --plastic-state requires a 'plastic' model\n")

    def test_invalid_options(self):
        usage = "solid: usage: solid [--direct[=MiB]] [--plastic-state] MODEL_FILE\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text(self.shear())
            for args in [(self.FLAG, self.FLAG, path), (self.FLAG,),
                         (self.FLAG + "=1", path), (path, self.FLAG),
                         (self.FLAG, "--direct"), (path, self.FLAG, "--direct"),
                         ("--direct", path, self.FLAG),
                         (self.FLAG, "--direct=0", path)]:
                with self.subTest(args=args):
                    result = subprocess.run([str(BINARY), *args], capture_output=True,
                                            text=True, timeout=120)
                    self.assertEqual((result.returncode, result.stdout, result.stderr),
                                     (2, "", usage))

    def test_pure_shear_history_and_voigt_order(self):
        # Yield at gamma = 0.001. Reversal and reloading each add 0.002
        # of absolute plastic shear while leaving the final tensor unchanged.
        for plane in range(3):
            for history, accumulated in [([1.], 0.003), ([0.125, 1., 1., 0., 1.], 0.007)]:
                with self.subTest(plane=plane, history=history):
                    result = self.solved(self.shear(plane, history), (self.FLAG,))
                    _, (row,), _ = parse(result.stdout)
                    stress, strain = [0.] * 6, [0.] * 6
                    stress[3 + plane] = 80e6
                    strain[3 + plane] = 2 * 0.0015
                    self.vector(row[:7], stress + [self.SY], 1e-5)
                    self.vector(row[7:], strain + [accumulated / math.sqrt(3)], 1e-14)

    def test_mixed_affine_history_with_free_center(self):
        length = 0.12
        corners = [tuple(length * x for x in point) for point in self.TET]
        nodes = corners + [(length / 4,) * 3]
        elements = [face + (4,) for face in itertools.combinations(range(4), 3)]
        matrix = ((1, 2, 4), (2, 2, -3), (4, -3, -3))
        fixes = {(n, a): dot(row, point) / 3000
                 for n, point in enumerate(corners) for a, row in enumerate(matrix)}
        hardening = 24e9
        text = model_text(nodes, elements, fixes, {}, 200e9, 0.25,
                          plastic=(self.SY, hardening), fractions=[0.125, 1., 1., 0., 1., 0.875])
        direction = [1, 2, -3, 4, -6, 8]
        eps = [3310 / 1331 * x / 12000 for x in direction]
        p = 6830 / 1331 * 0.001 / math.sqrt(3)
        # Trace-free affine strain gives sigma = 2G (epsilon - epsilon_p).
        scale = 160e9 * (4 * 0.875 - 3310 / 1331) / 12000
        stress = [scale * matrix[i][j] for i, j in STRAINS]
        vm = math.sqrt(108) * scale  # M:M = 72
        # Constant stress on the parent tetrahedron gives V sigma grad(N).
        gradients = [(-1, -1, -1), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        pcg = None
        for options in [(self.FLAG,), ("--direct", self.FLAG), (self.FLAG, "--direct=64")]:
            with self.subTest(options=options):
                output = self.solved(text, options).stdout
                self.assertIn("# solver cg " if len(options) == 1 else "# solver ldlt ", output)
                points, rows, info = parse(output)
                self.assertEqual((len(points), len(rows), info["free"]), (5, 4, 3))
                self.vector(points[4][3:6], [61.25e-6, 8.75e-6, -17.5e-6], 1e-13)
                self.vector(points[4][6:], [0.] * 3, 1e-6)
                for point, gradient in zip(points, gradients):
                    reaction = [length**2 / 6 * scale * dot(row, gradient) for row in matrix]
                    self.vector(point[6:], reaction, 1e-6)
                for row in rows:
                    self.vector(row[:7], stress + [vm], 1e-4)
                    self.vector(row[7:], eps + [p], 1e-13)
                    net = math.sqrt((2 * dot(row[7:10], row[7:10])
                                     + dot(row[10:13], row[10:13])) / 3)
                    self.assertGreater(row[13], net)
                    self.assertGreater(row[13], (row[6] - self.SY) / hardening)
                if pcg is None:
                    pcg = points, rows
                else:
                    for point, ref in zip(points, pcg[0]):
                        self.vector(point[3:6], ref[3:6], 1e-13)
                        self.vector(point[6:], ref[6:], 1e-6)
                    for row, ref in zip(rows, pcg[1]):
                        self.vector(row[:7], ref[:7], 1e-4)
                        self.vector(row[7:], ref[7:], 1e-13)

    def test_element_override_unload_reload(self):
        for history, shear, accumulated in [([1., 0.], 0.001, 0.005),
                                            ([1., 0., 1.], 0.003, 0.007)]:
            with self.subTest(history=history):
                text = self.shear(fractions=history, heterogeneous=True)
                _, (plastic, elastic), _ = parse(self.solved(text, (self.FLAG,)).stdout)
                self.vector(plastic[7:], [0., 0., 0., shear, 0., 0.,
                                          accumulated / math.sqrt(3)], 1e-14)
                self.assertEqual(elastic[7:], [0.] * 7)
                self.vector([elastic[3]], [320e6 * history[-1]], 1e-5)


if __name__ == "__main__":
    unittest.main()
