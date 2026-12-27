"""Tests of the built binary, standard library only.

Expected values come from closed-form solutions, or from internal forces
recomputed here from the 6x6 isotropic matrix and strain operator, written
independently of the solver. The solver accepts a relative residual of 1e-8 and
targets 1e-10; the meshes here are small and well conditioned, so 1e-7 holds.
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
BINARY = Path(os.environ.get("SOLID_BINARY", ROOT / "build" / "solid"))
REL = 1e-7
STRAINS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))  # xx yy zz xy yz zx


def run(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        return subprocess.run([str(BINARY), str(path)], capture_output=True, text=True, timeout=120)


def model_text(nodes, elements, fixes, forces, e=210e9, nu=0.3):
    """`nodes` [(x, y, z)], `elements` [(i, j, k, l)], `fixes` and `forces`
    {(node, axis): value}; indices from 0 here, from 1 in the file."""
    lines = [f"material {e!r} {nu!r}"]
    lines += [f"node {i + 1} {x!r} {y!r} {z!r}" for i, (x, y, z) in enumerate(nodes)]
    lines += [f"element {i + 1} " + " ".join(str(n + 1) for n in tet) for i, tet in enumerate(elements)]
    lines += [f"fix {n + 1} {'xyz'[a]} {v!r}" for (n, a), v in fixes.items()]
    lines += [f"force {n + 1} {'xyz'[a]} {v!r}" for (n, a), v in forces.items()]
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
        unit body translated by 1 m. The answer is the translation with zero
        stress; when stiffness times displacement underflows it is refused."""
        def body(origin, size):
            return [origin] + [tuple(origin[a] + size * (a == b) for a in range(3)) for b in range(3)]

        def model(size, shift):
            nodes = body((2.0, 2.0, 2.0), 1.0) + body((0.0, 0.0, 0.0), size)
            fixes = {(n, a): 0.0 for n in range(8) for a in range(3)}
            fixes.update({(n, 0): 1.0 if n < 4 else shift for n in range(8)})
            del fixes[(5, 0)]
            return model_text(nodes, [(0, 1, 2, 3), (4, 5, 6, 7)], fixes, {}, 1e300, 0.0)

        for size, shift in ((1e-40, 1e-300), (1e-90, 1e-250), (1e-10, 1e-300)):
            with self.subTest(size=size, shift=shift):
                self.refused(model(size, shift), "underflows", status=1)
        for size, shift in ((1e-40, 1e-200), (1.0, 1e-300), (1e-40, 1.0)):
            with self.subTest(size=size, shift=shift):
                result = run(model(size, shift))
                self.assertEqual(result.returncode, 0, result.stderr)
                nodes, elements, _ = parse(result.stdout)
                self.close(nodes[5][3], shift, shift)
                # Rounding of the displacement, seen through E / size.
                self.close(elements[1][0], 0.0, 1e300 * shift / size)

    def test_command_line_and_range(self):
        for args, message in (([], "usage"), (["/nonexistent"], "cannot read")):
            result = subprocess.run([str(BINARY), *args], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)
        self.refused(model_text(self.TET, [(0, 1, 2, 3)], self.HELD, {(3, 2): 1e300}, e=1e-300),
                     "range", status=1)


if __name__ == "__main__":
    unittest.main()
