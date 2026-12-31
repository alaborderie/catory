"""2D T3 modal analysis: analytical checks, algebra and refusals."""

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
from catory.modal import modal_2d_from_model, solve_modal_2d  # noqa: E402


def clamp_xmin(mesh):
    return [(node, axis) for node, (x, _) in enumerate(mesh.points)
            if abs(x) <= 1e-15 for axis in ("x", "y")]


def bar_fixed(mesh):
    fixed = [(node, "y") for node in range(len(mesh.points))]
    fixed += [(node, "x") for node, (x, _) in enumerate(mesh.points)
              if abs(x) <= 1e-15]
    return fixed


def reference_matrices(mesh, young, poisson, density, thickness,
                       plane_strain, fixed, formulation):
    """Independent small-mesh T3 K_ff and M_ff assembly used by the checks."""
    free = {}
    for node in range(len(mesh.points)):
        for axis, name in enumerate("xy"):
            if (node, name) not in fixed:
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
        coords = [mesh.points[node] for node in cell]
        (x1, y1), (x2, y2), (x3, y3) = coords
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
            for j in range(6):
                if dofs[i] < 0 or dofs[j] < 0:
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


def free_vector(result, mode, free):
    values = [0.0] * (2 * result.n_nodes)
    for node, (ux, uy) in enumerate(mode.displacements):
        values[2 * node] = ux
        values[2 * node + 1] = uy
    return [values[2 * node + axis] for node in range(result.n_nodes)
            for axis in (0, 1) if (node, axis) in free]


def matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


class BarAnalytical(unittest.TestCase):
    """Fixed-free 1D bar: exact f_k = (2k-1)/(4L) sqrt(E/rho)."""

    L = 1.0
    E = 210e9
    rho = 7850.0

    def solve(self, nx, formulation="consistent", n_modes=3):
        mesh = catory.rectangle(self.L, 0.01, nx, 1)
        return solve_modal_2d(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, thickness_m=1.0,
            fixed_dofs=bar_fixed(mesh), n_modes=n_modes,
            mass_formulation=formulation)

    def exact(self, k):
        return (2 * k - 1) / (4 * self.L) * math.sqrt(self.E / self.rho)

    def test_first_three_frequencies_and_convergence(self):
        coarse = self.solve(10)
        fine = self.solve(20)
        finer = self.solve(40)
        self.assertEqual(fine.n_free_dofs, 40)
        for k in (1, 2, 3):
            with self.subTest(mode=k):
                exact = self.exact(k)
                errors = []
                for result in (coarse, fine, finer):
                    mode = result.modes[k - 1]
                    self.assertGreater(mode.frequency_hz, exact)
                    errors.append(mode.frequency_hz / exact - 1.0)
                # P1 consistent mass converges from above, O(h^2).
                self.assertGreater(errors[0], errors[1])
                self.assertGreater(errors[1], errors[2])
                ratio = errors[0] / errors[1]
                self.assertGreater(ratio, 3.6)
                self.assertLess(ratio, 4.4)
                self.assertLess(errors[1], 0.007 if k == 3 else 0.003)
                self.assertLess(errors[2], 0.005)
                self.assertLess(mode.relative_residual, 1e-10)
        for mode in fine.modes:
            self.assertLess(mode.relative_residual, 1e-11)

    def test_lumped_mass_bounds(self):
        consistent = self.solve(20, "consistent")
        lumped = self.solve(20, "lumped")
        for k in (1, 2, 3):
            exact = self.exact(k)
            self.assertGreater(consistent.modes[k - 1].frequency_hz, exact)
            self.assertLess(lumped.modes[k - 1].frequency_hz, exact)
        self.assertEqual(consistent.total_mass_kg, lumped.total_mass_kg)
        self.assertAlmostEqual(consistent.total_mass_kg, self.rho * 0.01, places=12)
        for mode in lumped.modes:
            self.assertLess(mode.relative_residual, 1e-10)
            self.assertEqual(mode.modal_mass_kg, 1.0)


class CantileverAnalytical(unittest.TestCase):
    """Slender T3 cantilever against Euler-Bernoulli bending frequencies."""

    L = 1.0
    h = 0.05
    E = 210e9
    rho = 7850.0
    beta = (1.87510407, 4.69409113)

    def exact(self, index):
        inertia = self.h ** 3 / 12.0
        area = self.h
        return (self.beta[index] ** 2 / (2 * math.pi * self.L ** 2)
                * math.sqrt(self.E * inertia / (self.rho * area)))

    def solve(self, nx):
        mesh = catory.rectangle(self.L, self.h, nx, 2)
        return solve_modal_2d(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, thickness_m=1.0,
            fixed_dofs=clamp_xmin(mesh), n_modes=2)

    def test_bending_frequencies_and_refinement(self):
        coarse = self.solve(10)
        fine = self.solve(20)
        self.assertLessEqual(fine.n_free_dofs, 150)
        errors = {}
        for k in (1, 2):
            with self.subTest(mode=k):
                exact = self.exact(k - 1)
                fc = coarse.modes[k - 1].frequency_hz
                ff = fine.modes[k - 1].frequency_hz
                # The constant-strain T3 bending mode is stiffer than the
                # Euler-Bernoulli limit; record the real bound honestly.
                self.assertGreater(fc, exact)
                self.assertGreater(ff, exact)
                ec, ef = fc / exact - 1.0, ff / exact - 1.0
                self.assertLess(ef, ec)
                self.assertLess(ec, 2.0)
                self.assertLess(ef, 0.80)
                errors[k] = (ec, ef)
        self.assertLess(fine.modes[0].relative_residual, 1e-10)
        self.assertLess(fine.modes[1].relative_residual, 1e-10)
        self.assertGreater(errors[1][1], 0.0)

    def test_plane_strain_is_stiffer_for_positive_poisson(self):
        mesh = catory.rectangle(1.0, 0.1, 4, 1)
        fixed = clamp_xmin(mesh)
        stress = solve_modal_2d(
            mesh, young_Pa=100e9, poisson=0.3, density_kg_m3=2500.0,
            fixed_dofs=fixed, n_modes=2, plane_strain=False)
        strain = solve_modal_2d(
            mesh, young_Pa=100e9, poisson=0.3, density_kg_m3=2500.0,
            fixed_dofs=fixed, n_modes=2, plane_strain=True)
        self.assertFalse(stress.plane_strain)
        self.assertTrue(strain.plane_strain)
        self.assertGreater(strain.modes[0].frequency_hz,
                           stress.modes[0].frequency_hz)


class AlgebraicProperties(unittest.TestCase):
    def test_reference_orthogonality_residual_and_mass(self):
        mesh = catory.rectangle(1.0, 0.1, 3, 2)
        fixed = clamp_xmin(mesh)
        fixed_set = set(fixed)
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                E, nu, rho, thickness = 100e9, 0.25, 2700.0, 0.02
                result = solve_modal_2d(
                    mesh, young_Pa=E, poisson=nu, density_kg_m3=rho,
                    thickness_m=thickness, fixed_dofs=fixed,
                    n_modes=4, mass_formulation=formulation)
                K, M, free, n = reference_matrices(
                    mesh, E, nu, rho, thickness, False, fixed_set, formulation)
                self.assertEqual(result.n_free_dofs, n)
                self.assertEqual(result.n_nodes, len(mesh.points))
                self.assertEqual(result.n_elements, len(mesh.cells))
                self.assertEqual(result.plane_strain, False)
                self.assertEqual(result.mass_formulation, formulation)
                self.assertAlmostEqual(
                    result.total_mass_kg, rho * thickness * 0.1, places=12)
                vectors = [free_vector(result, mode, free)
                           for mode in result.modes]
                for i, mode in enumerate(result.modes):
                    self.assertEqual(mode.mode_index, i + 1)
                    self.assertEqual(len(mode.displacements), len(mesh.points))
                    self.assertEqual(mode.modal_mass_kg, 1.0)
                    self.assertAlmostEqual(
                        mode.omega_rad_s, 2 * math.pi * mode.frequency_hz,
                        places=9)
                    self.assertAlmostEqual(
                        mode.eigenvalue, mode.omega_rad_s ** 2, places=4)
                    self.assertLess(mode.relative_residual, 1e-11)
                    self.assertGreater(mode.max_displacement_m, 0.0)
                    largest = max(math.hypot(ux, uy)
                                  for ux, uy in mode.displacements)
                    self.assertAlmostEqual(largest, mode.max_displacement_m,
                                           places=12)
                    # Deterministic positive sign on the largest component.
                    flat = [value for row in mode.displacements for value in row]
                    index = max(range(len(flat)), key=lambda j: abs(flat[j]))
                    self.assertGreaterEqual(flat[index], 0.0)
                for i in range(len(vectors)):
                    for j in range(len(vectors)):
                        expected = 1.0 if i == j else 0.0
                        self.assertLessEqual(
                            abs(dot(vectors[i], matvec(M, vectors[j])) - expected),
                            1e-12)
                        kij = dot(vectors[i], matvec(K, vectors[j]))
                        target = (
                            result.modes[i].eigenvalue if i == j else 0.0)
                        scale = max(1.0, abs(result.modes[i].eigenvalue))
                        self.assertLessEqual(abs(kij - target), 1e-10 * scale)
                # Modes are sorted by increasing frequency.
                freqs = [mode.frequency_hz for mode in result.modes]
                self.assertEqual(freqs, sorted(freqs))

    def test_json_and_vtu_export(self):
        mesh = catory.rectangle(1.0, 0.1, 3, 1)
        result = solve_modal_2d(
            mesh, young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            fixed_dofs=clamp_xmin(mesh), n_modes=3)
        encoded = json.dumps(result.to_dict(), allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["n_nodes"], len(mesh.points))
        self.assertEqual(len(decoded["modes"]), 3)
        self.assertEqual(decoded["mass_formulation"], "consistent")
        self.assertEqual(
            decoded["modes"][0]["displacements"],
            [list(row) for row in result.modes[0].displacements])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mode.vtu"
            result.write_vtu(mesh, path, mode_index=2)
            root = ET.parse(path).getroot()
            point_data = root.find(".//PointData")
            names = [array.get("Name") for array in point_data]
            self.assertIn("mode_displacement_m", names)
            fields = {array.get("Name"): float(array.text)
                      for array in root.findall(".//FieldData/DataArray")}
            self.assertEqual(fields["mode_index"], 2.0)
            self.assertAlmostEqual(
                fields["frequency_hz"], result.modes[1].frequency_hz)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(mesh, path, mode_index=4)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(mesh, path, mode_index=True)


class Invariances(unittest.TestCase):
    E, nu, rho, thickness = 120e9, 0.27, 3000.0, 0.01

    def solve(self, mesh, fixed, n_modes=4, **options):
        return solve_modal_2d(
            mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=fixed, n_modes=n_modes, **options)

    def test_vertex_cyclic_permutation_invariance(self):
        mesh = catory.rectangle(1.2, 0.2, 4, 2)
        permuted = catory.Mesh(
            list(mesh.points),
            [(cell[1], cell[2], cell[0]) for cell in mesh.cells])
        fixed = clamp_xmin(mesh)
        first = self.solve(mesh, fixed)
        second = self.solve(permuted, fixed)
        for a, b in zip(first.modes, second.modes):
            self.assertLess(
                abs(a.frequency_hz - b.frequency_hz) / a.frequency_hz, 1e-10)
            for pa, pb in zip(a.displacements, b.displacements):
                self.assertLess(
                    math.hypot(pa[0] - pb[0], pa[1] - pb[1]), 1e-10)

    def test_geometric_scale_invariance(self):
        mesh = catory.rectangle(1.2, 0.2, 4, 2)
        scale = 2.5
        scaled = catory.Mesh(
            [(x * scale, y * scale) for x, y in mesh.points],
            list(mesh.cells))
        fixed = clamp_xmin(mesh)
        base = self.solve(mesh, fixed, n_modes=3)
        big = self.solve(scaled, fixed, n_modes=3)
        for a, b in zip(base.modes, big.modes):
            self.assertLess(
                abs(a.frequency_hz / scale - b.frequency_hz)
                / b.frequency_hz, 1e-10)
        self.assertAlmostEqual(
            big.total_mass_kg, base.total_mass_kg * scale * scale, places=10)

    def test_fixed_dofs_mapping_and_sequence_agree(self):
        mesh = catory.rectangle(1.0, 0.1, 3, 1)
        fixed = clamp_xmin(mesh)
        mapping = {dof: 0.0 for dof in fixed}
        a = self.solve(mesh, fixed, n_modes=3)
        b = self.solve(mesh, mapping, n_modes=3)
        self.assertEqual(
            [m.frequency_hz for m in a.modes],
            [m.frequency_hz for m in b.modes])

    def test_plane_model_helper(self):
        mesh = catory.rectangle(1.0, 0.1, 3, 1)
        model = catory.PlaneModel(mesh, self.E, self.nu, self.thickness)
        model.clamp("xmin")
        direct = self.solve(mesh, clamp_xmin(mesh), n_modes=3)
        via_model = modal_2d_from_model(
            model, density_kg_m3=self.rho, n_modes=3)
        self.assertEqual(
            [m.frequency_hz for m in direct.modes],
            [m.frequency_hz for m in via_model.modes])
        self.assertEqual(direct.total_mass_kg, via_model.total_mass_kg)
        strain_model = catory.PlaneModel(
            mesh, self.E, self.nu, self.thickness, plane_strain=True)
        strain_model.clamp("xmin")
        strain = modal_2d_from_model(
            strain_model, density_kg_m3=self.rho, n_modes=3)
        self.assertTrue(strain.plane_strain)
        direct_strain = self.solve(
            mesh, clamp_xmin(mesh), n_modes=3, plane_strain=True)
        self.assertEqual(
            [m.frequency_hz for m in direct_strain.modes],
            [m.frequency_hz for m in strain.modes])

    def test_plane_model_helper_refusals(self):
        mesh = catory.rectangle(1.0, 0.1, 3, 1)
        linear = catory.PlaneModel(mesh, self.E, self.nu, self.thickness)
        linear.clamp("xmin")
        with self.assertRaises(catory.ModelError):
            modal_2d_from_model(
                catory.box(1, 1, 1, 1, 1, 1), density_kg_m3=self.rho)
        plastic = catory.PlaneModel(
            mesh, self.E, self.nu, self.thickness, plastic=(1e8, 1e9))
        with self.assertRaises(catory.ModelError):
            modal_2d_from_model(plastic, density_kg_m3=self.rho)
        moved = catory.PlaneModel(mesh, self.E, self.nu, self.thickness)
        moved.fix(0, ux=1e-6)
        with self.assertRaises(catory.ModelError):
            modal_2d_from_model(moved, density_kg_m3=self.rho)
        self.assertIsNotNone(linear)


class Refusals(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.rectangle(1.0, 0.1, 3, 1)
        self.fixed = clamp_xmin(self.mesh)
        self.base = dict(
            young_Pa=100e9, poisson=0.25, density_kg_m3=2700.0,
            thickness_m=0.02, fixed_dofs=self.fixed, n_modes=2)

    def test_invalid_parameters(self):
        cases = [
            ("young_Pa", 0.0), ("young_Pa", -1.0), ("young_Pa", float("nan")),
            ("young_Pa", float("inf")), ("young_Pa", True), ("young_Pa", "1"),
            ("poisson", -1.0), ("poisson", -1.5), ("poisson", 0.5),
            ("poisson", 1.0), ("poisson", float("nan")), ("poisson", False),
            ("density_kg_m3", 0.0), ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")), ("density_kg_m3", True),
            ("thickness_m", 0.0), ("thickness_m", -0.1),
            ("thickness_m", float("nan")), ("thickness_m", False),
            ("n_modes", 0), ("n_modes", -1), ("n_modes", True),
            ("n_modes", 1.5), ("n_modes", 1000),
            ("mass_formulation", "rowsum"), ("mass_formulation", None),
            ("mass_formulation", 1), ("plane_strain", 1),
            ("plane_strain", "true"), ("tol", 0.0), ("tol", -1e-12),
            ("tol", float("nan")), ("tol", float("inf")), ("tol", 2.0),
            ("tol", True),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                options = dict(self.base)
                options[name] = value
                with self.assertRaises(catory.ModelError):
                    solve_modal_2d(self.mesh, **options)

    def test_invalid_mesh_and_dofs(self):
        with self.assertRaises(catory.ModelError):
            solve_modal_2d(
                catory.box(1, 1, 1, 1, 1, 1), **self.base)
        with self.assertRaises(catory.ModelError):
            solve_modal_2d("mesh", **self.base)
        reversed_mesh = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 2, 1)])
        with self.assertRaisesRegex(catory.ModelError, "area"):
            solve_modal_2d(
                reversed_mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x"), (0, "y")],
                n_modes=1)
        for bad_fixed in (
            [(0, "z")], [(99, "x")], [(True, "x")], [(0, 2)],
            [(0, True)], "xmin", [("bad",)],
        ):
            with self.subTest(bad_fixed=bad_fixed):
                options = dict(self.base)
                options["fixed_dofs"] = bad_fixed
                with self.assertRaises(catory.ModelError):
                    solve_modal_2d(self.mesh, **options)
        options = dict(self.base)
        options["fixed_dofs"] = {(0, "x"): 1e-4}
        with self.assertRaisesRegex(catory.ModelError, "homogeneous"):
            solve_modal_2d(self.mesh, **options)
        options = dict(self.base)
        options["fixed_dofs"] = {(0, "x"): float("nan")}
        with self.assertRaises(catory.ModelError):
            solve_modal_2d(self.mesh, **options)
        with self.assertRaisesRegex(catory.ModelError, "free DOFs"):
            solve_modal_2d(self.mesh, **dict(
                self.base, n_modes=1000))

    def test_mechanisms_and_dense_limit(self):
        with self.assertRaisesRegex(catory.ModelError, "mechanism|rigid"):
            solve_modal_2d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, n_modes=1)
        with self.assertRaisesRegex(catory.ModelError, "mechanism|rigid|definite"):
            solve_modal_2d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x"), (0, "y")],
                n_modes=1)
        with self.assertRaisesRegex(catory.ModelError, "mechanism|rigid|definite"):
            fixed = [(node, "x") for node in range(len(self.mesh.points))]
            solve_modal_2d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=fixed, n_modes=1)
        mesh = catory.rectangle(1.0, 1.0, 11, 10)
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_modal_2d(
                mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x"), (0, "y")],
                n_modes=1)
        with self.assertRaisesRegex(catory.ModelError, "free DOFs"):
            solve_modal_2d(
                self.mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=self.fixed,
                n_modes=self.base["n_modes"] * 1000)

    def test_strict_residual_limit_refuses_ill_conditioned_sliver(self):
        mesh = catory.rectangle(1.0, 1e-4, 3, 1)
        fixed = clamp_xmin(mesh)
        with self.assertRaises(catory.SolveFailed):
            solve_modal_2d(
                mesh, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                thickness_m=1.0, fixed_dofs=fixed, n_modes=1)

    def test_write_vtu_refuses_symlink(self):
        import tempfile
        from pathlib import Path
        result = solve_modal_2d(self.mesh, **self.base)
        with tempfile.TemporaryDirectory() as folder:
            real_target = Path(folder) / "keep.txt"
            real_target.write_text("do not touch", encoding="utf-8")
            link = Path(folder) / "mode.vtu"
            link.symlink_to(real_target)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                result.write_vtu(self.mesh, link, mode_index=1)
            self.assertEqual(real_target.read_text(encoding="utf-8"), "do not touch")

    def test_huge_int_10_5000_raises_model_error(self):
        huge = 10**5000
        for key in ("young_Pa", "poisson", "density_kg_m3", "thickness_m",
                    "tol", "n_modes", "plane_strain", "mass_formulation"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError):
                    solve_modal_2d(self.mesh, **dict(self.base, **{key: huge}))

    def test_near_singular_poisson_and_infinite_total_mass_refused(self):
        for bad_nu in (math.nextafter(0.5, 0.0), math.nextafter(-1.0, 0.0)):
            with self.subTest(nu=bad_nu):
                with self.assertRaisesRegex(catory.ModelError, "singular limits"):
                    solve_modal_2d(
                        self.mesh, **dict(self.base, poisson=bad_nu, plane_strain=True))
        # Huge constrained element causing total_mass_kg overflow.
        mesh = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
             (1e150, 0.0), (1e150, 1e150), (0.0, 1e150)],
            [(0, 1, 2), (3, 4, 5)],
        )
        fixed = [(0, "x"), (0, "y"), (1, "y"),
                 (3, "x"), (3, "y"), (4, "x"), (4, "y"), (5, "x"), (5, "y")]
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_2d(
                mesh, young_Pa=1.0, poisson=0.25, density_kg_m3=1e20,
                thickness_m=1.0, fixed_dofs=fixed, n_modes=1)
        # fsum overflow on total_area_terms must also raise ModelError(total_mass_kg).
        huge_rect = catory.rectangle(2e154, 1e154, 2, 1)
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_2d(
                huge_rect, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                thickness_m=1.0, fixed_dofs=clamp_xmin(huge_rect), n_modes=1)


if __name__ == "__main__":
    unittest.main()
