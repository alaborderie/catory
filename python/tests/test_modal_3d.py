"""3D T4 modal analysis: analytical checks, algebra and refusals."""

import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.modal3d import modal_3d_from_model, solve_modal_3d  # noqa: E402


def bar_fixed(mesh):
    fixed = []
    for node, (x, y, z) in enumerate(mesh.points):
        fixed.append((node, "y"))
        fixed.append((node, "z"))
        if abs(x) <= 1e-15:
            fixed.append((node, "x"))
    return fixed


def clamp_zmin(mesh):
    return [(node, axis) for node, (x, y, z) in enumerate(mesh.points)
            if abs(z) <= 1e-15 for axis in range(3)]


def symmetric_prism(width=1.0, height=3.0, layers=3):
    """Square prism with a 4-fold rotationally symmetric T4 mesh."""
    points = []
    for k in range(layers + 1):
        z = height * k / layers
        points.append((0.0, 0.0, z))
        half = 0.5 * width
        points.extend([
            (half, half, z), (-half, half, z),
            (-half, -half, z), (half, -half, z),
        ])

    def determinant(tet):
        p = [points[i] for i in tet]
        e1 = [p[1][a] - p[0][a] for a in range(3)]
        e2 = [p[2][a] - p[0][a] for a in range(3)]
        e3 = [p[3][a] - p[0][a] for a in range(3)]
        return (e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
                - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
                + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]))

    cells = []
    for k in range(layers):
        bottom = 5 * k
        top = 5 * (k + 1)
        for corner in range(4):
            following = (corner + 1) % 4
            a = bottom
            b = bottom + 1 + corner
            c = bottom + 1 + following
            ap = top
            bp = top + 1 + corner
            cp = top + 1 + following
            for tet in ((a, b, c, cp), (a, b, bp, cp), (a, ap, bp, cp)):
                if determinant(tet) < 0:
                    tet = (tet[0], tet[2], tet[1], tet[3])
                cells.append(tet)
    return catory.Mesh(points, cells)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def reference_matrices(mesh, young, poisson, density, fixed, formulation):
    """Independent B^T D B T4 reference assembly used by the checks."""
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


def free_vector(result, mode, free):
    values = [0.0] * (3 * result.n_nodes)
    for node, (ux, uy, uz) in enumerate(mode.displacements):
        values[3 * node] = ux
        values[3 * node + 1] = uy
        values[3 * node + 2] = uz
    return [values[3 * node + axis] for node in range(result.n_nodes)
            for axis in range(3) if (node, axis) in free]


def matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


class Bar3DAnalytical(unittest.TestCase):
    """Fixed-free T4 bar in pure traction-compression: exact 1D spectrum."""

    L = 1.0
    a = 0.01
    E = 210e9
    rho = 7850.0

    def solve(self, nx, formulation="consistent", n_modes=3):
        mesh = catory.box(self.L, self.a, self.a, nx, 1, 1)
        return solve_modal_3d(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, fixed_dofs=bar_fixed(mesh),
            n_modes=n_modes, mass_formulation=formulation)

    def exact(self, k):
        return (2 * k - 1) / (4 * self.L) * math.sqrt(self.E / self.rho)

    def test_first_three_frequencies_and_convergence(self):
        coarse = self.solve(4)
        fine = self.solve(8)
        finer = self.solve(16)
        self.assertEqual(coarse.n_free_dofs, 16)
        self.assertEqual(fine.n_free_dofs, 32)
        self.assertEqual(finer.n_free_dofs, 64)
        for k in (1, 2, 3):
            with self.subTest(mode=k):
                exact = self.exact(k)
                errors = []
                for result in (coarse, fine, finer):
                    mode = result.modes[k - 1]
                    self.assertGreater(mode.frequency_hz, exact)
                    errors.append(mode.frequency_hz / exact - 1.0)
                self.assertGreater(errors[0], errors[1])
                self.assertGreater(errors[1], errors[2])
                for ratio in (errors[0] / errors[1], errors[1] / errors[2]):
                    self.assertGreater(ratio, 3.5)
                    self.assertLess(ratio, 4.5)
                self.assertLess(errors[2], 0.011)
                self.assertLess(mode.relative_residual, 1e-10)
        for result in (coarse, fine, finer):
            for mode in result.modes:
                self.assertLess(mode.relative_residual, 1e-10)
                self.assertEqual(mode.modal_mass_kg, 1.0)
                self.assertEqual(len(mode.displacements), result.n_nodes)

    def test_lumped_mass_bounds_and_total_mass(self):
        consistent = self.solve(8, "consistent")
        lumped = self.solve(8, "lumped")
        for k in (1, 2, 3):
            exact = self.exact(k)
            self.assertGreater(consistent.modes[k - 1].frequency_hz, exact)
            self.assertLess(lumped.modes[k - 1].frequency_hz, exact)
        self.assertAlmostEqual(
            consistent.total_mass_kg, self.rho * self.L * self.a ** 2,
            places=11)
        self.assertAlmostEqual(
            lumped.total_mass_kg, consistent.total_mass_kg, places=12)
        for mode in lumped.modes:
            self.assertLess(mode.relative_residual, 1e-10)
            self.assertEqual(mode.modal_mass_kg, 1.0)


class CubicSymmetry(unittest.TestCase):
    """Symmetric square prism: the first bending pair is degenerate."""

    def test_degenerate_bending_pair(self):
        mesh = symmetric_prism(width=1.0, height=3.0, layers=3)
        fixed = [(node, axis)
                 for node, (x, y, z) in enumerate(mesh.points)
                 if abs(z) <= 1e-15 for axis in range(3)]
        result = solve_modal_3d(
            mesh, young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=fixed, n_modes=4)
        first, second = result.modes[0], result.modes[1]
        self.assertLess(
            abs(first.frequency_hz - second.frequency_hz) / first.frequency_hz,
            1e-11)
        self.assertLess(first.relative_residual, 1e-11)
        self.assertLess(second.relative_residual, 1e-11)
        K, M, free, n = reference_matrices(
            mesh, 200e9, 0.3, 7800.0, fixed, "consistent")
        vectors = [free_vector(result, mode, free)
                   for mode in result.modes]
        for i in range(len(vectors)):
            for j in range(len(vectors)):
                target = 1.0 if i == j else 0.0
                self.assertLessEqual(
                    abs(dot(vectors[i], matvec(M, vectors[j])) - target),
                    1e-11)
        # The degenerate pair is K-orthogonal as well (relative to its scale).
        self.assertLessEqual(
            abs(dot(vectors[0], matvec(K, vectors[1]))),
            1e-10 * max(1.0, abs(first.eigenvalue)))


class AlgebraicProperties(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        self.fixed = clamp_zmin(self.mesh)
        self.E, self.nu, self.rho = 100e9, 0.25, 2700.0

    def test_reference_orthogonality_residual_and_mass(self):
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = solve_modal_3d(
                    self.mesh, young_Pa=self.E, poisson=self.nu,
                    density_kg_m3=self.rho, fixed_dofs=self.fixed,
                    n_modes=4, mass_formulation=formulation)
                K, M, free, n = reference_matrices(
                    self.mesh, self.E, self.nu, self.rho, self.fixed,
                    formulation)
                self.assertEqual(result.n_free_dofs, n)
                self.assertEqual(result.n_nodes, len(self.mesh.points))
                self.assertEqual(result.n_elements, len(self.mesh.cells))
                self.assertEqual(result.mass_formulation, formulation)
                self.assertAlmostEqual(
                    result.total_mass_kg, self.rho * 1.0 * 0.3 * 0.2,
                    places=11)
                vectors = [free_vector(result, mode, free)
                           for mode in result.modes]
                for i, mode in enumerate(result.modes):
                    self.assertEqual(mode.mode_index, i + 1)
                    self.assertEqual(len(mode.displacements),
                                     len(self.mesh.points))
                    self.assertEqual(mode.modal_mass_kg, 1.0)
                    self.assertAlmostEqual(
                        mode.omega_rad_s, 2 * math.pi * mode.frequency_hz,
                        places=9)
                    self.assertAlmostEqual(
                        mode.eigenvalue, mode.omega_rad_s ** 2, places=4)
                    self.assertLess(mode.relative_residual, 1e-11)
                    self.assertGreater(mode.max_displacement_m, 0.0)
                    largest = max(math.hypot(*row)
                                  for row in mode.displacements)
                    self.assertAlmostEqual(
                        largest, mode.max_displacement_m, places=12)
                    flat = [value for row in mode.displacements for value in row]
                    index = max(range(len(flat)),
                                key=lambda j: abs(flat[j]))
                    self.assertGreaterEqual(flat[index], 0.0)
                for i in range(len(vectors)):
                    for j in range(len(vectors)):
                        expected = 1.0 if i == j else 0.0
                        self.assertLessEqual(
                            abs(dot(vectors[i], matvec(M, vectors[j]))
                                - expected),
                            1e-12)
                        kij = dot(vectors[i], matvec(K, vectors[j]))
                        target = (
                            result.modes[i].eigenvalue if i == j else 0.0)
                        scale = max(1.0, abs(result.modes[i].eigenvalue))
                        self.assertLessEqual(abs(kij - target),
                                             1e-10 * scale)
                freqs = [mode.frequency_hz for mode in result.modes]
                self.assertEqual(freqs, sorted(freqs))

    def test_json_and_vtu_export(self):
        result = solve_modal_3d(
            self.mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, fixed_dofs=self.fixed, n_modes=3)
        encoded = json.dumps(result.to_dict(), allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["n_nodes"], len(self.mesh.points))
        self.assertEqual(decoded["n_elements"], len(self.mesh.cells))
        self.assertEqual(len(decoded["modes"]), 3)
        self.assertEqual(decoded["mass_formulation"], "consistent")
        self.assertEqual(
            decoded["modes"][0]["displacements"],
            [list(row) for row in result.modes[0].displacements])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mode.vtu"
            result.write_vtu(self.mesh, path, mode_index=2)
            root = ET.parse(path).getroot()
            point_data = root.find(".//PointData")
            names = [array.get("Name") for array in point_data]
            self.assertIn("mode_displacement_m", names)
            fields = {array.get("Name"): float(array.text)
                      for array in root.findall(".//FieldData/DataArray")}
            self.assertEqual(fields["mode_index"], 2.0)
            self.assertAlmostEqual(
                fields["frequency_hz"], result.modes[1].frequency_hz)
            self.assertAlmostEqual(
                fields["omega_rad_s"], result.modes[1].omega_rad_s)
            self.assertAlmostEqual(
                fields["eigenvalue"], result.modes[1].eigenvalue)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(self.mesh, path, mode_index=4)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(self.mesh, path, mode_index=True)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(
                    catory.rectangle(1.0, 0.1, 2, 1), path)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(catory.box(2.0, 0.3, 0.2, 2, 1, 1), path)


class Invariances(unittest.TestCase):
    E, nu, rho = 120e9, 0.27, 3000.0

    def solve(self, mesh, fixed, n_modes=4, **options):
        return solve_modal_3d(
            mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, fixed_dofs=fixed,
            n_modes=n_modes, **options)

    def test_vertex_permutation_invariance(self):
        mesh = catory.box(1.2, 0.2, 0.15, 3, 1, 1)
        fixed = bar_fixed(mesh)
        permuted = catory.Mesh(
            list(mesh.points),
            [(cell[2], cell[0], cell[3], cell[1]) for cell in mesh.cells])
        first = self.solve(mesh, fixed, n_modes=3)
        second = self.solve(permuted, fixed, n_modes=3)
        for a, b in zip(first.modes, second.modes):
            self.assertLess(
                abs(a.frequency_hz - b.frequency_hz) / a.frequency_hz, 1e-10)
            for pa, pb in zip(a.displacements, b.displacements):
                self.assertLess(
                    math.dist(pa, pb), 1e-9)

    def test_geometric_scale_invariance(self):
        mesh = catory.box(1.2, 0.4, 0.3, 1, 1, 1)
        fixed = clamp_zmin(mesh)
        scale = 2.5
        scaled = catory.Mesh(
            [(x * scale, y * scale, z * scale)
             for x, y, z in mesh.points],
            list(mesh.cells))
        base = self.solve(mesh, fixed, n_modes=3)
        big = self.solve(scaled, fixed, n_modes=3)
        for a, b in zip(base.modes, big.modes):
            self.assertLess(
                abs(a.frequency_hz / scale - b.frequency_hz)
                / b.frequency_hz, 1e-10)
        self.assertAlmostEqual(
            big.total_mass_kg, base.total_mass_kg * scale ** 3,
            places=6)

    def test_fixed_dofs_mapping_and_sequence_agree(self):
        mesh = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        fixed = clamp_zmin(mesh)
        mapping = {(node, axis): 0.0 for node, axis in fixed}
        a = self.solve(mesh, fixed, n_modes=3)
        b = self.solve(mesh, mapping, n_modes=3)
        self.assertEqual(
            [m.frequency_hz for m in a.modes],
            [m.frequency_hz for m in b.modes])

    def test_solid_model_helper(self):
        mesh = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        model = catory.SolidModel(mesh, self.E, self.nu)
        model.clamp("zmin")
        direct = self.solve(mesh, clamp_zmin(mesh), n_modes=3)
        via_model = modal_3d_from_model(
            model, density_kg_m3=self.rho, n_modes=3)
        self.assertEqual(
            [m.frequency_hz for m in direct.modes],
            [m.frequency_hz for m in via_model.modes])
        self.assertEqual(direct.total_mass_kg, via_model.total_mass_kg)

    def test_solid_model_helper_refusals(self):
        mesh = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        linear = catory.SolidModel(mesh, self.E, self.nu)
        linear.clamp("zmin")
        with self.assertRaises(catory.ModelError):
            modal_3d_from_model(
                catory.PlaneModel(
                    catory.rectangle(1.0, 0.1, 2, 1),
                    self.E, self.nu, thickness=0.01),
                density_kg_m3=self.rho)
        plastic = catory.SolidModel(
            mesh, self.E, self.nu, plastic=(1e8, 1e9))
        with self.assertRaises(catory.ModelError):
            modal_3d_from_model(plastic, density_kg_m3=self.rho)
        hyper = catory.SolidModel(
            mesh, self.E, self.nu, hyperelastic=True)
        with self.assertRaises(catory.ModelError):
            modal_3d_from_model(hyper, density_kg_m3=self.rho)
        friction = catory.SolidModel(
            mesh, self.E, self.nu, frictions={"zmax": (0.0, 0.2)})
        with self.assertRaises(catory.ModelError):
            modal_3d_from_model(friction, density_kg_m3=self.rho)
        group = mesh.cell_group([0, 1])
        multimaterial = catory.SolidModel(mesh, self.E, self.nu)
        multimaterial.assign_material(
            group, catory.Material(young=self.E, poisson=self.nu))
        with self.assertRaises(catory.ModelError):
            modal_3d_from_model(multimaterial, density_kg_m3=self.rho)
        thermal = catory.SolidModel(mesh, self.E, self.nu)
        thermal_model = catory.ThermalModel(mesh, conductivity=1.0)
        thermal_result = catory.ThermalResult(
            mesh, [0.0] * len(mesh.points),
            [0.0] * len(mesh.points),
            [(0.0, 0.0, 0.0)] * len(mesh.cells),
            "K", 0, 0.0, {}, "cg", 0)
        thermal.thermal_expansion(
            thermal_result, alpha=1e-5, reference=0.0)
        with self.assertRaises(catory.ModelError):
            modal_3d_from_model(thermal, density_kg_m3=self.rho)
        moved = catory.SolidModel(mesh, self.E, self.nu)
        moved.fix(0, ux=1e-6)
        with self.assertRaises(catory.ModelError):
            modal_3d_from_model(moved, density_kg_m3=self.rho)
        self.assertIsNotNone(linear)
        self.assertIsNotNone(thermal_model)


class Refusals(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        self.fixed = clamp_zmin(self.mesh)
        self.base = dict(
            young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            fixed_dofs=self.fixed, n_modes=2)

    def test_invalid_parameters(self):
        cases = [
            ("young_Pa", 0.0), ("young_Pa", -1.0), ("young_Pa", float("nan")),
            ("young_Pa", float("inf")), ("young_Pa", True), ("young_Pa", "1"),
            ("poisson", -1.0), ("poisson", -1.5), ("poisson", 0.5),
            ("poisson", 1.0), ("poisson", float("nan")), ("poisson", False),
            ("density_kg_m3", 0.0), ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")), ("density_kg_m3", True),
            ("n_modes", 0), ("n_modes", -1), ("n_modes", True),
            ("n_modes", 1.5), ("n_modes", 1000),
            ("mass_formulation", "rowsum"), ("mass_formulation", None),
            ("mass_formulation", 1), ("tol", 0.0), ("tol", -1e-12),
            ("tol", float("nan")), ("tol", float("inf")), ("tol", 2.0),
            ("tol", True),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                options = dict(self.base)
                options[name] = value
                with self.assertRaises(catory.ModelError):
                    solve_modal_3d(self.mesh, **options)

    def test_invalid_mesh_and_dofs(self):
        with self.assertRaises(catory.ModelError):
            solve_modal_3d(
                catory.rectangle(1.0, 0.1, 2, 1), **self.base)
        with self.assertRaises(catory.ModelError):
            solve_modal_3d("mesh", **self.base)
        flattened = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        flattened.points[1] = flattened.points[0]
        with self.assertRaisesRegex(catory.ModelError, "volume"):
            solve_modal_3d(flattened, **self.base)
        huge = catory.Mesh(
            [(0.0, 0.0, 0.0), (1e308, 0.0, 0.0),
             (0.0, 1e308, 0.0), (0.0, 0.0, 1e308)],
            [(0, 1, 2, 3)])
        with self.assertRaisesRegex(catory.ModelError, "volume"):
            solve_modal_3d(huge, **dict(
                self.base, fixed_dofs=[(0, "x"), (0, "y"), (0, "z")]))
        empty = catory.box(1.0, 0.3, 0.2, 1, 1, 1)
        empty.cells = []
        with self.assertRaisesRegex(catory.ModelError, "element"):
            solve_modal_3d(empty, **self.base)
        for bad_fixed in (
            [(0, "w")], [(99, "x")], [(True, "x")], [(0, 3)],
            [(0, True)], "zmin", [("bad",)], [(0,)],
        ):
            with self.subTest(bad_fixed=bad_fixed):
                options = dict(self.base)
                options["fixed_dofs"] = bad_fixed
                with self.assertRaises(catory.ModelError):
                    solve_modal_3d(self.mesh, **options)
        options = dict(self.base)
        options["fixed_dofs"] = {(0, "x"): 1e-4}
        with self.assertRaisesRegex(catory.ModelError, "homogeneous"):
            solve_modal_3d(self.mesh, **options)
        options = dict(self.base)
        options["fixed_dofs"] = {(0, "x"): float("nan")}
        with self.assertRaises(catory.ModelError):
            solve_modal_3d(self.mesh, **options)
        with self.assertRaisesRegex(catory.ModelError, "free DOFs"):
            solve_modal_3d(self.mesh, **dict(
                self.base, n_modes=1000))

    def test_mechanisms_and_dense_limit(self):
        with self.assertRaisesRegex(catory.ModelError, "mechanism|rigid"):
            solve_modal_3d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, n_modes=1)
        with self.assertRaisesRegex(catory.ModelError, "mechanism|rigid|definite"):
            solve_modal_3d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")], n_modes=1)
        mesh = catory.box(1.0, 1.0, 1.0, 4, 4, 4)
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_modal_3d(
                mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")], n_modes=1)
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in range(3)]
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_modal_3d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=all_fixed, n_modes=1)

    def test_write_vtu_refuses_symlinks(self):
        result = solve_modal_3d(self.mesh, **self.base)
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            real_target = folder_path / "keep.txt"
            real_target.write_text("do not touch", encoding="utf-8")
            link = folder_path / "mode.vtu"
            link.symlink_to(real_target)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                result.write_vtu(self.mesh, link, mode_index=1)
            self.assertEqual(
                real_target.read_text(encoding="utf-8"), "do not touch")
            real_dir = folder_path / "real"
            real_dir.mkdir()
            linked_dir = folder_path / "linked"
            linked_dir.symlink_to(real_dir)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                result.write_vtu(
                    self.mesh, linked_dir / "mode.vtu", mode_index=1)
            self.assertEqual(list(real_dir.iterdir()), [])

    def test_huge_int_10_5000_raises_model_error(self):
        huge = 10 ** 5000
        for key in ("young_Pa", "poisson", "density_kg_m3",
                    "tol", "n_modes", "mass_formulation"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError):
                    solve_modal_3d(
                        self.mesh, **dict(self.base, **{key: huge}))
        with self.assertRaises(catory.ModelError):
            solve_modal_3d(
                self.mesh, **dict(self.base, fixed_dofs=[(huge, "x")]))
        with self.assertRaises(catory.ModelError):
            solve_modal_3d(
                self.mesh,
                **dict(self.base, fixed_dofs={(0, "x"): huge}))

    def test_near_singular_poisson_and_total_mass_overflow(self):
        for bad_nu in (math.nextafter(0.5, 0.0),
                       math.nextafter(-1.0, 0.0)):
            with self.subTest(nu=bad_nu):
                with self.assertRaisesRegex(
                        catory.ModelError, "singular limits"):
                    solve_modal_3d(
                        self.mesh, **dict(self.base, poisson=bad_nu))
        heavy = catory.box(2.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_3d(
                heavy, young_Pa=100e9, poisson=0.25,
                density_kg_m3=1e308, fixed_dofs=clamp_zmin(heavy),
                n_modes=1)
        # fsum overflow on total_volume_terms must also raise
        # ModelError(total_mass_kg): two finite-volume huge tetrahedra.
        huge_mesh = catory.Mesh(
            [(0.0, 0.0, 0.0), (1e103, 0.0, 0.0),
             (0.0, 1e103, 0.0), (0.0, 0.0, 1e103),
             (0.0, 0.0, -1e103)],
            [(0, 1, 2, 3), (0, 1, 2, 4)])
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_3d(
                huge_mesh, young_Pa=1.0, poisson=0.25,
                density_kg_m3=1.0,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")], n_modes=1)

    def test_tiny_young_residual_and_mechanism_independent_of_tol(self):
        cube = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaises(catory.SolveFailed):
            solve_modal_3d(
                cube, young_Pa=1e-170, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=clamp_zmin(cube), n_modes=1, tol=1.0)
        pin_node0 = [(0, "x"), (0, "y"), (0, "z")]
        for young in (1.0, 1e-170):
            with self.subTest(young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "mechanism|rigid|definite"):
                    solve_modal_3d(
                        cube, young_Pa=young, poisson=0.3, density_kg_m3=1.0,
                        fixed_dofs=pin_node0, n_modes=1, tol=1.0)


if __name__ == "__main__":
    unittest.main()
