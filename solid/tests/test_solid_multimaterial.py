"""Dedicated 3D T4 multi-material tests (``material_element``) on the real solid binary.

Standard library only. Covers:
- Two materials in series in 3D uniaxial tension on T4, exact closed-form
  displacement, stress and reaction fields (PCG and ``--direct``).
- Invariance to the declaration order of ``material_element`` lines.
- Refusals: duplicate/unknown/out-of-range ids, malformed or non-finite values,
  unsupported combinations with plasticity, hyperelasticity and friction, and
  unrepresentable material contrasts.
- A thermoelastic bilayer under uniform heating in 3D plane strain with an
  exact piecewise-constant analytic solution (both materials, own E, nu and
  alpha, PCG and ``--direct``, exact force/moment equilibrium).
- A free-bending thermoelastic bilayer against the closed-form Timoshenko
  plane-strain solution, with exact self-equilibrated analytic end tractions,
  exact force/moment equilibrium, PCG and ``--direct`` agreement, and mesh
  convergence of the stress field towards the analytic solution.
"""

import math
import os
import subprocess
import tempfile
import unittest
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("SOLID_BINARY", ROOT / "build" / "solid"))


def run_solid(text, options=()):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        return subprocess.run(
            [str(BINARY), *options, str(path)],
            capture_output=True, text=True, timeout=120,
        )


def parse_output(text):
    nodes = {}
    elements = {}
    equilibrium = None
    solver = None
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "#":
            if len(parts) >= 2 and parts[1] == "equilibrium":
                equilibrium = {
                    parts[i]: float(parts[i + 1])
                    for i in range(2, len(parts) - 1, 2)
                }
            elif len(parts) >= 2 and parts[1] == "solver":
                solver = line
            continue
        if parts[0] == "node":
            idx = int(parts[1]) - 1
            nodes[idx] = (
                tuple(float(v) for v in parts[2:5]),
                tuple(float(v) for v in parts[5:8]),
                tuple(float(v) for v in parts[8:11]),
            )
        elif parts[0] == "element":
            idx = int(parts[1]) - 1
            elements[idx] = (
                tuple(float(v) for v in parts[2:8]),
                float(parts[8]),
            )
    return nodes, elements, equilibrium, solver


def box_mesh(nx, ny, nz, lx=1.0, ly=1.0, lz=1.0):
    """Conforming structured T4 mesh with 6 * nx * ny * nz tetrahedra."""
    points = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                points.append((lx * i / nx, ly * j / ny, lz * k / nz))

    def nid(i, j, k):
        return (k * (ny + 1) + j) * (nx + 1) + i

    cells = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n000 = nid(i, j, k)
                n100 = nid(i + 1, j, k)
                n010 = nid(i, j + 1, k)
                n110 = nid(i + 1, j + 1, k)
                n001 = nid(i, j, k + 1)
                n101 = nid(i + 1, j, k + 1)
                n011 = nid(i, j + 1, k + 1)
                n111 = nid(i + 1, j + 1, k + 1)
                cells.extend([
                    (n000, n100, n110, n111),
                    (n000, n110, n010, n111),
                    (n000, n010, n011, n111),
                    (n000, n011, n001, n111),
                    (n000, n001, n101, n111),
                    (n000, n101, n100, n111),
                ])
    return points, cells


def model_text(nodes, elements, fixes, forces, e=200e9, nu=0.3,
               material_elements=(), expansion=None, expansion_elements=None,
               temperatures=None, extra_lines=()):
    lines = [f"material {e!r} {nu!r}"]
    if expansion is not None:
        lines.append(f"expansion {expansion[0]!r} {expansion[1]!r}")
    lines.extend(extra_lines)
    for element, (young, poisson) in material_elements:
        lines.append(f"material_element {element + 1} {young!r} {poisson!r}")
    if expansion_elements is not None:
        for element, alpha in expansion_elements.items():
            lines.append(f"expansion_element {element + 1} {alpha!r}")
    for i, (x, y, z) in enumerate(nodes, 1):
        lines.append(f"node {i} {x!r} {y!r} {z!r}")
    for i, (a, b, c, d) in enumerate(elements, 1):
        lines.append(f"element {i} {a + 1} {b + 1} {c + 1} {d + 1}")
    axes = ("x", "y", "z")
    for (node, axis), value in fixes.items():
        lines.append(f"fix {node + 1} {axes[axis]} {value!r}")
    for (node, axis), value in forces.items():
        lines.append(f"force {node + 1} {axes[axis]} {value!r}")
    if temperatures is not None:
        for i, temp in enumerate(temperatures, 1):
            lines.append(f"temperature {i} {temp!r}")
    return "\n".join(lines) + "\n"


def x_faces(points, cells, x, tol=1e-12):
    faces = {}
    for cell in cells:
        for i in range(4):
            face = tuple(cell[j] for j in range(4) if j != i)
            if all(abs(points[n][0] - x) <= tol for n in face):
                faces.setdefault(tuple(sorted(face)), face)
    return list(faces.values())


def face_area(points, face):
    a, b, c = (points[n] for n in face)
    u = [b[k] - a[k] for k in range(3)]
    v = [c[k] - a[k] for k in range(3)]
    cross = [u[1] * v[2] - u[2] * v[1],
             u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0]]
    return 0.5 * math.sqrt(sum(value * value for value in cross))


def uniform_traction_x(points, cells, x, traction, sign):
    """Consistent nodal fx on the x-face for a linear traction sigma_xx(z)."""
    forces = {}
    for face in x_faces(points, cells, x):
        area = face_area(points, face)
        values = [traction(points[n][2]) for n in face]
        for i, node in enumerate(face):
            combined = values[i] * 2.0 + values[(i + 1) % 3] + values[(i + 2) % 3]
            value = sign * area * combined / 12.0
            forces[(node, 0)] = forces.get((node, 0), 0.0) + value
    return forces


def add_forces(first, second):
    out = dict(first)
    for key, value in second.items():
        out[key] = out.get(key, 0.0) + value
    return out


def close(test, got, want, scale, rel=1e-7):
    test.assertLessEqual(abs(got - want), rel * max(abs(scale), 1.0),
                         f"{got!r} != {want!r} (scale {scale!r})")


def check_equilibrium_zero(test, equilibrium, force_scale, length, rel=1e-7):
    for key in ("sum_fx_N", "sum_fy_N", "sum_fz_N"):
        test.assertLessEqual(abs(equilibrium[key]), rel * force_scale,
                             f"{key}={equilibrium[key]!r}")
    for key in ("sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
        test.assertLessEqual(abs(equilibrium[key]), rel * force_scale * length,
                             f"{key}={equilibrium[key]!r}")


def reaction_resultants(points, reactions):
    force = [0.0, 0.0, 0.0]
    moment = [0.0, 0.0, 0.0]
    for node, reaction in reactions.items():
        x, y, z = points[node]
        for a in range(3):
            force[a] += reaction[a]
        moment[0] += y * reaction[2] - z * reaction[1]
        moment[1] += z * reaction[0] - x * reaction[2]
        moment[2] += x * reaction[1] - y * reaction[0]
    return force, moment


def lame_constants(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return lam, mu


class TestSolidMaterialElementInput(unittest.TestCase):
    TET = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    ALL_FIXED = {(node, axis): 0.0 for node in range(4) for axis in range(3)}

    def base(self, extra=""):
        return model_text(self.TET, [(0, 1, 2, 3)], self.ALL_FIXED, {},
                          1.0, 0.3, extra_lines=()) + extra

    def test_valid_single_material_element(self):
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                result = run_solid(
                    self.base("material_element 1 2000.0 0.2\n"), options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")

    def test_malformed_invalid_and_duplicate_material_element(self):
        base = self.base()
        material = "material_element 1 2000.0 0.2\n"
        cases = [
            (base + "material_element 1 2000.0\n",
             "expected: material_element id E_Pa nu"),
            (base + "material_element 1 2000.0 0.2 1\n",
             "expected: material_element id E_Pa nu"),
            (base + "material_element 0 2000.0 0.2\n", "identifiers start at 1"),
            (base + "material_element x 2000.0 0.2\n", "positive integer"),
            (base + "material_element 1 0.0 0.2\n", "invalid material"),
            (base + "material_element 1 -1.0 0.2\n", "invalid material"),
            (base + "material_element 1 2000.0 0.5\n", "invalid material"),
            (base + "material_element 1 2000.0 -1.0\n", "invalid material"),
            (base + "material_element 1 nan 0.2\n", "not finite"),
            (base + "material_element 1 2000.0 inf\n", "not finite"),
            (base + material + "material_element 1 3000.0 0.25\n", "given twice"),
            (base + "material_element 2 2000.0 0.2\n", "element does not exist"),
            (base.replace("material 1.0 0.3\n", material), "missing 'material'"),
        ]
        for text, message in cases:
            with self.subTest(message=message):
                result = run_solid(text)
                self.assertEqual((result.returncode, result.stdout), (2, ""),
                                 result.stderr)
                self.assertIn(message, result.stderr)

    def test_unsupported_combinations_are_refused(self):
        base = self.base("material_element 1 2000.0 0.2\n")
        cases = [
            (base.replace("material 1.0 0.3\n",
                          "material 1.0 0.3\nplastic 1e6 0.0\n"),
             "'material_element' cannot be combined with 'plastic'"),
            (base.replace("material 1.0 0.3\n",
                          "material 1.0 0.3\nhyperelastic\n"),
             "'material_element' cannot be combined with 'hyperelastic'"),
            (base.replace("material 1.0 0.3\n",
                          "material 1.0 0.3\nfriction 4 1.0 0.2\n"),
             "'material_element' cannot be combined with 'friction'"),
        ]
        for text, message in cases:
            with self.subTest(message=message):
                result = run_solid(text)
                self.assertEqual((result.returncode, result.stdout), (2, ""),
                                 result.stderr)
                self.assertIn(message, result.stderr)

    def test_unrepresentable_contrast_is_refused(self):
        points, cells = box_mesh(2, 1, 1, 1.0, 1.0, 1.0)
        fixes = {(node, axis): 0.0
                 for node in range(len(points)) for axis in range(3)}
        forces = {}
        for base_e, overrides, expected in (
                (1.0, [(1, (1e-200, 0.3))], "precision threshold"),
                (1e300, [(1, (1e-100, 0.3))], "material contrast of element 2"),
        ):
            text = model_text(points, cells, fixes, forces, base_e, 0.3,
                              material_elements=overrides)
            with self.subTest(overrides=overrides):
                result = run_solid(text)
                self.assertEqual((result.returncode, result.stdout), (2, ""),
                                 result.stderr)
                self.assertIn(expected, result.stderr)


class TestSolidTwoMaterialsSeries(unittest.TestCase):
    SIGMA = 100e6
    E1, NU1 = 210e9, 0.3
    E2, NU2 = 70e9, 0.1  # same nu/E as material 1, so free uniaxial stress is exact

    @classmethod
    def setUpClass(cls):
        cls.points, cls.cells = box_mesh(4, 1, 1, 2.0, 1.0, 1.0)
        cls.overrides = []
        for index, cell in enumerate(cls.cells):
            x = sum(cls.points[n][0] for n in cell) / 4.0
            if x > 1.0:
                cls.overrides.append((index, (cls.E2, cls.NU2)))

    def make_forces(self):
        return uniform_traction_x(self.points, self.cells, 2.0,
                                  lambda z: self.SIGMA, 1.0)

    def text(self, overrides):
        points, cells = self.points, self.cells
        def nid(x, y, z):
            return next(i for i, p in enumerate(points)
                        if abs(p[0] - x) < 1e-12 and abs(p[1] - y) < 1e-12
                        and abs(p[2] - z) < 1e-12)
        fixes = {(nid(0.0, 0.0, 0.0), 0): 0.0,
                 (nid(0.0, 0.0, 0.0), 1): 0.0,
                 (nid(0.0, 0.0, 0.0), 2): 0.0,
                 (nid(0.0, 1.0, 0.0), 2): 0.0}
        for node, point in enumerate(points):
            if abs(point[0]) < 1e-12:
                fixes[(node, 0)] = 0.0
        forces = self.make_forces()
        return model_text(points, cells, fixes, forces,
                          self.E1, self.NU1, material_elements=overrides)

    def check_exact(self, result, direct):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        nodes, elements, equilibrium, solver = parse_output(result.stdout)
        self.assertIn("ldlt" if direct else "cg", solver)
        sigma = self.SIGMA
        for node, ((x, y, z), displacement, _) in nodes.items():
            if x <= 1.0:
                ux = sigma * x / self.E1
            else:
                ux = sigma * (1.0 / self.E1 + (x - 1.0) / self.E2)
            lateral = self.NU1 / self.E1 * sigma
            self.assertAlmostEqual(displacement[0], ux, delta=abs(ux) * 1e-9 + 1e-12)
            self.assertAlmostEqual(displacement[1], -lateral * y,
                                   delta=abs(lateral * y) * 1e-9 + 1e-12)
            self.assertAlmostEqual(displacement[2], -lateral * z,
                                   delta=abs(lateral * z) * 1e-9 + 1e-12)
        for stress, vm in elements.values():
            self.assertAlmostEqual(stress[0], sigma, delta=abs(sigma) * 1e-8)
            for value in stress[1:]:
                self.assertAlmostEqual(value, 0.0, delta=abs(sigma) * 1e-8)
            self.assertAlmostEqual(vm, sigma, delta=abs(sigma) * 1e-8)
        # Total reaction on x = 0 balances the applied traction.
        total_rx = sum(reaction[0] for _, _, reaction in nodes.values())
        total_ry = sum(reaction[1] for _, _, reaction in nodes.values())
        total_rz = sum(reaction[2] for _, _, reaction in nodes.values())
        close(self, total_rx, -sigma * 1.0, sigma, 1e-8)
        close(self, total_ry, 0.0, sigma, 1e-8)
        close(self, total_rz, 0.0, sigma, 1e-8)
        check_equilibrium_zero(self, equilibrium, sigma * 1.0, 2.0, 1e-7)

    def test_series_traction_exact_pcg_and_direct(self):
        text = self.text(self.overrides)
        outputs = {}
        for options, direct in (((), False), (("--direct",), True)):
            with self.subTest(direct=direct):
                result = run_solid(text, options)
                self.check_exact(result, direct)
                outputs[direct] = parse_output(result.stdout)
        for kind in (0, 1):
            for node in outputs[False][0]:
                for component in range(3):
                    a = outputs[False][0][node][kind][component]
                    b = outputs[True][0][node][kind][component]
                    self.assertAlmostEqual(a, b, delta=max(abs(a), 1.0) * 1e-8)

    def test_material_element_order_is_invariant(self):
        forward = self.text(self.overrides)
        reverse = self.text(list(reversed(self.overrides)))
        self.assertNotEqual(forward, reverse)
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                a = run_solid(forward, options)
                b = run_solid(reverse, options)
                self.assertEqual(a.returncode, 0, a.stderr)
                self.assertEqual(b.returncode, 0, b.stderr)
                self.assertEqual(a.stdout, b.stdout)
                self.assertEqual(a.stderr, b.stderr)

    def test_text_before_mesh_and_after_mesh_are_equivalent(self):
        forward = self.text(self.overrides)
        # Move the material_element lines after the element table.
        lines = forward.splitlines()
        moved = [line for line in lines if line.startswith("material_element ")]
        rest = [line for line in lines if not line.startswith("material_element ")]
        insert = next(i for i, line in enumerate(rest)
                      if line.startswith("element ")) + len(self.cells)
        reordered = "\n".join(rest[:insert] + moved + rest[insert:]) + "\n"
        a = run_solid(forward)
        b = run_solid(reordered)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(b.returncode, 0, b.stderr)
        self.assertEqual(a.stdout, b.stdout)


def bilayer_reference(heated, layers):
    """Exact plane-strain constrained-flat bilayer stress and strain.

    layers = [(E, nu, alpha, thickness)] bottom to top.  uy = uz = 0, ux free
    in x with common axial strain eps0 enforcing zero axial resultant.
    """
    dT = Q(50) if heated else Q(0)
    lame = [lame_constants(E, nu) for E, nu, _, _ in layers]
    thermal = []
    for (E, nu, alpha, _), (lam, mu) in zip(layers, lame):
        thermal.append(E * alpha * dT / (1 - 2 * nu))
    numerator = sum(h * t for (_, _, _, h), t in zip(layers, thermal))
    denominator = sum(h * (lam + 2 * mu)
                      for (_, _, _, h), (lam, mu) in zip(layers, lame))
    eps0 = numerator / denominator
    out = []
    for (E, nu, alpha, h), (lam, mu), t in zip(layers, lame, thermal):
        sxx = (lam + 2 * mu) * eps0 - t
        syy = lam * eps0 - t
        szz = syy
        vm2 = ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) / 2
        out.append((sxx, syy, szz, math.sqrt(float(vm2))))
    return eps0, out, lame, thermal, dT


def timoshenko_plane_strain_bilayer(layers):
    """Exact plane-strain free-bending Timoshenko solution, z in [0, H].

    Each layer (E, nu, alpha, z0, z1); plane strain in y (eps_yy = 0), free
    bending in x-z with sigma_zz = 0 and uniform heating dT = 50 K.
    """
    dT = Q(50)
    C, T = [], []
    for E, nu, alpha, z0, z1 in layers:
        C.append(E / (1 - nu * nu))
        T.append((1 + nu) * alpha * dT)
    A0 = sum(c * (z1 - z0) for c, (*_, z0, z1) in zip(C, layers))
    A1 = sum(c * (z1 * z1 - z0 * z0) / 2 for c, (*_, z0, z1) in zip(C, layers))
    A2 = sum(c * (z1 ** 3 - z0 ** 3) / 3 for c, (*_, z0, z1) in zip(C, layers))
    Nt = sum(c * t * (z1 - z0) for c, t, (*_, z0, z1) in zip(C, T, layers))
    Mt = sum(c * t * (z1 * z1 - z0 * z0) / 2
             for c, t, (*_, z0, z1) in zip(C, T, layers))
    det = A0 * A2 - A1 * A1
    eps0 = (Nt * A2 - Mt * A1) / det
    curvature = (A0 * Mt - A1 * Nt) / det
    # Exact axial resultant and moment identities.
    assert A0 * eps0 + A1 * curvature - Nt == 0
    assert A1 * eps0 + A2 * curvature - Mt == 0

    def sigma(layer, z):
        index, (E, nu, alpha, z0, z1) = layer
        return C[index] * (eps0 + curvature * Q(z) - T[index])

    def exact_stress_at(z):
        zq = Q(str(z))
        for index, layer in enumerate(layers):
            z0, z1 = layer[3], layer[4]
            if z0 <= zq < z1 or (index == len(layers) - 1 and z0 <= zq <= z1):
                return float(sigma((index, layer), zq))
        raise AssertionError(z)
    return {"eps0": eps0, "curvature": curvature,
            "C": C, "T": T, "layers": layers,
            "sigma": sigma, "stress_at": exact_stress_at}


class TestSolidBilayerThermoelastic(unittest.TestCase):
    E1, NU1, A1 = 210e9, 0.3, 12e-6
    E2, NU2, A2 = 70e9, 0.33, 24e-6
    H = 0.2
    L = 0.2
    W = 0.1
    TREF = 20.0
    T = 70.0

    def build_mesh(self, nx, nz):
        points, cells = box_mesh(nx, 1, nz, self.L, self.W, self.H)
        upper = [i for i, cell in enumerate(cells)
                 if sum(points[n][2] for n in cell) / 4.0 > self.H / 2.0]
        return points, cells, upper

    def nid(self, points, x, y, z):
        return next(i for i, p in enumerate(points)
                    if abs(p[0] - x) < 1e-12 and abs(p[1] - y) < 1e-12
                    and abs(p[2] - z) < 1e-12)

    def flat_text(self):
        points, cells, upper = self.build_mesh(2, 4)
        layers = [(Q(210) * 10**9, Q(3, 10), Q(12, 10**6), Q(1, 10)),
                  (Q(70) * 10**9, Q(33, 100), Q(24, 10**6), Q(1, 10))]
        eps0, expected, lame, thermal, dT = bilayer_reference(True, layers)
        overrides = [(cell, (self.E2, self.NU2)) for cell in upper]
        expansion = {cell: self.A2 for cell in upper}
        fixes = {(node, axis): 0.0
                 for node in range(len(points)) for axis in (1, 2)}
        L = self.L
        for node, point in enumerate(points):
            if abs(point[0]) < 1e-12:
                fixes[(node, 0)] = 0.0
            elif abs(point[0] - L) < 1e-12:
                fixes[(node, 0)] = float(eps0 * Q(str(L)))
        text = model_text(
            points, cells, fixes, {}, self.E1, self.NU1,
            material_elements=overrides,
            expansion=(self.A1, self.TREF), expansion_elements=expansion,
            temperatures=[self.T] * len(points))
        return points, cells, upper, eps0, expected, lame, thermal, dT, text

    def test_plane_strain_bilayer_exact_pcg_and_direct(self):
        points, cells, upper, eps0, expected, lame, thermal, dT, text = \
            self.flat_text()
        upper_set = set(upper)
        layer_index = [1 if cell in upper_set else 0 for cell in range(len(cells))]
        for options, direct in (((), False), (("--direct",), True)):
            with self.subTest(direct=direct):
                result = run_solid(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                nodes, elements, equilibrium, solver = parse_output(result.stdout)
                self.assertIn("ldlt" if direct else "cg", solver)
                for node, ((x, y, z), displacement, _) in nodes.items():
                    self.assertAlmostEqual(displacement[0], float(eps0) * x,
                                           delta=abs(float(eps0 * Q(str(x)))) * 1e-10)
                    self.assertEqual(displacement[1], 0.0)
                    self.assertEqual(displacement[2], 0.0)
                for e, (stress, vm) in elements.items():
                    sxx, syy, szz, exact_vm = expected[layer_index[e]]
                    self.assertAlmostEqual(stress[0], float(sxx),
                                           delta=abs(float(sxx)) * 1e-8)
                    self.assertAlmostEqual(stress[1], float(syy),
                                           delta=abs(float(syy)) * 1e-8)
                    self.assertAlmostEqual(stress[2], float(szz),
                                           delta=abs(float(szz)) * 1e-8)
                    for value in stress[3:]:
                        self.assertAlmostEqual(value, 0.0, delta=abs(float(sxx)) * 1e-8)
                    self.assertAlmostEqual(vm, exact_vm,
                                           delta=max(abs(exact_vm), 1.0) * 1e-8)
                # Exact axial resultant N = 0 in the analytic stress field.
                N = sum(Q(str(0.1)) * expected[i][0] for i in (0, 1))
                self.assertEqual(N, 0)
                force_scale = max(abs(float(sxx)) for sxx, *_ in expected) * self.L * self.W
                check_equilibrium_zero(self, equilibrium, force_scale,
                                       self.L + self.H, 1e-7)

    def free_bending_text(self, nx, nz):
        points, cells, upper = self.build_mesh(nx, nz)
        layers = [
            (Q(210) * 10**9, Q(3, 10), Q(12, 10**6), Q(0), Q(1, 10)),
            (Q(70) * 10**9, Q(33, 100), Q(24, 10**6), Q(1, 10), Q(2, 10)),
        ]
        reference = timoshenko_plane_strain_bilayer(layers)
        overrides = [(cell, (self.E2, self.NU2)) for cell in upper]
        expansion = {cell: self.A2 for cell in upper}
        fixes = {(node, 1): 0.0 for node in range(len(points))}
        n0 = self.nid(points, 0.0, 0.0, 0.0)
        n1 = self.nid(points, self.L, 0.0, 0.0)
        fixes[(n0, 0)] = 0.0
        fixes[(n0, 2)] = 0.0
        fixes[(n1, 2)] = 0.0
        # Exact self-equilibrated analytic end tractions on x = 0 and x = L.
        forces = {}
        for x, sign in ((0.0, -1.0), (self.L, 1.0)):
            for face in x_faces(points, cells, x):
                area = face_area(points, face)
                values = [reference["stress_at"](points[n][2]) for n in face]
                for i, node in enumerate(face):
                    value = sign * area / 12.0 * (
                        2.0 * values[i] + values[(i + 1) % 3]
                        + values[(i + 2) % 3])
                    forces[(node, 0)] = forces.get((node, 0), 0.0) + value
        text = model_text(
            points, cells, fixes, forces, self.E1, self.NU1,
            material_elements=overrides,
            expansion=(self.A1, self.TREF), expansion_elements=expansion,
            temperatures=[self.T] * len(points))
        # Exact analytic self-equilibrium of the applied end loads.
        total = [0.0, 0.0, 0.0]
        moment = [0.0, 0.0, 0.0]
        for (node, axis), value in forces.items():
            x, y, z = points[node]
            total[axis] += value
            if axis == 0:
                moment[1] += z * value
                moment[2] -= y * value
        scale = max(abs(value) for value in forces.values())
        self.assertLessEqual(abs(total[0]), 1e-9 * scale)
        self.assertLessEqual(abs(moment[1]), 1e-9 * scale * self.L)
        return points, cells, reference, text

    def relative_stress_error(self, points, cells, reference, result):
        nodes, elements, equilibrium, solver = parse_output(result.stdout)
        # First verify the reported equilibrium and net reactions.
        force_scale = max(abs(value) for value in
                          [reference["stress_at"](points[n][2])
                           for n in range(len(points))]) * self.L * self.W
        check_equilibrium_zero(self, equilibrium, force_scale, self.L + self.H, 1e-7)
        net_force, net_moment = reaction_resultants(
            points, {node: reaction for node, (_, _, reaction) in nodes.items()})
        for value in net_force:
            self.assertLessEqual(abs(value), 1e-7 * force_scale)
        for value in net_moment:
            self.assertLessEqual(abs(value), 1e-7 * force_scale * (self.L + self.H))
        error2 = exact2 = 0.0
        for e, (stress, _) in elements.items():
            cell = cells[e]
            z = sum(points[n][2] for n in cell) / 4.0
            exact = reference["stress_at"](z)
            error2 += (stress[0] - exact) ** 2
            exact2 += exact ** 2
        return math.sqrt(error2 / exact2)

    def test_free_bending_timoshenko_pcg_and_direct(self):
        points, cells, reference, text = self.free_bending_text(4, 8)
        self.assertTrue(reference["stress_at"](0.0) < 0.0)
        self.assertTrue(reference["stress_at"](0.09) > 0.0)
        self.assertTrue(reference["stress_at"](0.11) < 0.0)
        outputs = {}
        for options, direct in (((), False), (("--direct",), True)):
            with self.subTest(direct=direct):
                result = run_solid(text, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                nodes, elements, equilibrium, solver = parse_output(result.stdout)
                self.assertIn("ldlt" if direct else "cg", solver)
                error = self.relative_stress_error(points, cells, reference, result)
                # Coarse structured T4 bending converges from below at O(h).
                self.assertLess(error, 0.5)
                outputs[direct] = result.stdout
        # PCG and direct agree to solver accuracy on the same model.
        a_nodes, a_elements, _, _ = parse_output(outputs[False])
        b_nodes, b_elements, _, _ = parse_output(outputs[True])
        for node in a_nodes:
            for axis in range(3):
                got = a_nodes[node][1][axis]
                want = b_nodes[node][1][axis]
                self.assertAlmostEqual(got, want, delta=max(abs(got), 1e-12) * 1e-7)
        for e in a_elements:
            for got, want in zip(a_elements[e][0], b_elements[e][0]):
                self.assertAlmostEqual(got, want, delta=max(abs(got), 1.0) * 1e-6)

    def test_free_bending_mesh_convergence_towards_timoshenko(self):
        errors = []
        for nx, nz in ((4, 8), (8, 16)):
            points, cells, reference, text = self.free_bending_text(nx, nz)
            result = run_solid(text)
            self.assertEqual(result.returncode, 0, result.stderr)
            errors.append(self.relative_stress_error(points, cells, reference, result))
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[1], 0.3)

    def test_high_contrast_pcg_does_not_accept_unconverged_solution(self):
        points, cells = box_mesh(2, 1, 1, 2.0, 1.0, 1.0)
        lines = ["material 1e11 0.0"]
        for nid, (x, y, z) in enumerate(points, 1):
            lines.append(f"node {nid} {x!r} {y!r} {z!r}")
        for eid, (n1, n2, n3, n4) in enumerate(cells, 1):
            lines.append(f"element {eid} {n1 + 1} {n2 + 1} {n3 + 1} {n4 + 1}")
            xc = sum(points[n][0] for n in (n1, n2, n3, n4)) / 4.0
            if xc > 1.0:
                lines.append(f"material_element {eid} 1e25 0.0")
        for nid, (x, y, z) in enumerate(points, 1):
            if x == 0.0:
                lines.append(f"fix {nid} x 0")
                if y == 0.0:
                    lines.append(f"fix {nid} y 0")
                if z == 0.0:
                    lines.append(f"fix {nid} z 0")
            elif x == 2.0:
                lines.append(f"force {nid} x 25e6")
        text = "\n".join(lines) + "\n"
        result = run_solid(text)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not converge", result.stderr.lower())

    def test_near_singular_poisson_refused(self):
        for bad_nu in (-0.9999999999999999, 0.4999999999999999):
            with self.subTest(nu=bad_nu):
                text = "\n".join([
                    "material 1e9 0.25",
                    "node 1 0 0 0",
                    "node 2 1 0 0",
                    "node 3 0 1 0",
                    "node 4 0 0 1",
                    "element 1 1 2 3 4",
                    f"material_element 1 1e9 {bad_nu!r}",
                    "fix 1 x 0", "fix 1 y 0", "fix 1 z 0",
                    "fix 2 x 0.001", "fix 2 y 0", "fix 2 z 0",
                    "fix 3 x 0", "fix 3 y 0.001", "fix 3 z 0",
                    "fix 4 x 0", "fix 4 y 0", "fix 4 z 0.001",
                ]) + "\n"
                result = run_solid(text)
                self.assertEqual(result.returncode, 2)
                self.assertIn("singular limits", result.stderr.lower())

    def test_combined_scale_diagnostic_distinct_from_f64_overflow(self):
        text = "\n".join([
            "material 1e11 0.25",
            "node 1 0 0 0", "node 2 1 0 0", "node 3 0 1 0", "node 4 0 0 1",
            "node 5 0 0 0", "node 6 1e-99 0 0", "node 7 0 1e-99 0",
            "node 8 0 0 1e-99",
            "element 1 1 2 3 4",
            "element 2 5 6 7 8",
            "material_element 2 1e9 0.25",
            "fix 1 x 0", "fix 1 y 0", "fix 1 z 0",
            "fix 2 y 0", "fix 2 z 0", "fix 3 z 0",
            "fix 5 x 0", "fix 5 y 0", "fix 5 z 0",
            "fix 6 y 0", "fix 6 z 0", "fix 7 z 0",
        ]) + "\n"
        result = run_solid(text)
        self.assertEqual(result.returncode, 2)
        self.assertIn("precision threshold", result.stderr.lower())
        self.assertNotIn("outside the f64 range", result.stderr.lower())


if __name__ == "__main__":
    unittest.main()
