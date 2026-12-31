"""2D T3 linear buckling: Euler column, algebra, VTU and refusals."""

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
from catory.buckling2d import (BucklingMode2D, BucklingResult2D,  # noqa: E402
                               solve_buckling_2d)
from catory.errors import ModelError  # noqa: E402


L = 1.0
H = 0.05
T = 0.01
E = 210e9
P_REF = 1000.0


def clamp_xmin(mesh):
    return [(node, axis) for node, (x, _) in enumerate(mesh.points)
            if abs(x) <= 1e-12 for axis in ("x", "y")]


def tip_forces(mesh, total, length=L, sign=-1.0):
    """Consistent nodal x forces for a uniform traction on the x = length edge."""
    ys = sorted({y for x, y in mesh.points if abs(x - length) <= 1e-12})
    if len(ys) == 1:
        weights = {ys[0]: 1.0}
    else:
        span = ys[-1] - ys[0]
        weights = {}
        for index, y in enumerate(ys):
            if index == 0:
                w = 0.5 * (ys[1] - ys[0])
            elif index == len(ys) - 1:
                w = 0.5 * (ys[-1] - ys[-2])
            else:
                w = 0.5 * (ys[index + 1] - ys[index - 1])
            weights[y] = w / span
    return {
        (node, "x"): sign * total * weights[y]
        for node, (x, y) in enumerate(mesh.points)
        if abs(x - length) <= 1e-12
    }


def matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def norm(vector):
    return math.hypot(*vector) if vector else 0.0


def reference_system(mesh, young, poisson, thickness, plane_strain, fixed,
                     displacements=None):
    """Independent T3 assembly of K_ff and, from stresses, K_g_ff."""
    free = []
    free_map = {}
    fixed_set = set(fixed)
    for node in range(len(mesh.points)):
        for axis, name in enumerate("xy"):
            if (node, name) in fixed_set:
                continue
            free_map[(node, axis)] = len(free)
            free.append((node, axis))
    n = len(free)
    if plane_strain:
        factor = young / ((1 + poisson) * (1 - 2 * poisson))
        D = ((factor * (1 - poisson), factor * poisson, 0.0),
             (factor * poisson, factor * (1 - poisson), 0.0),
             (0.0, 0.0, factor * (1 - 2 * poisson) / 2.0))
    else:
        factor = young / (1 - poisson * poisson)
        D = ((factor, factor * poisson, 0.0),
             (factor * poisson, factor, 0.0),
             (0.0, 0.0, factor * (1 - poisson) / 2.0))
    K = [[0.0] * n for _ in range(n)]
    Kg = [[0.0] * n for _ in range(n)] if displacements is not None else None
    for cell in mesh.cells:
        (x1, y1), (x2, y2), (x3, y3) = (mesh.points[node] for node in cell)
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = area2 / 2.0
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
        dofs = [free_map.get((cell[i // 2], i % 2), -1) for i in range(6)]
        for i in range(6):
            for j in range(6):
                if dofs[i] < 0 or dofs[j] < 0:
                    continue
                K[dofs[i]][dofs[j]] += thickness * area * sum(
                    B[r][i] * DB[r][j] for r in range(3))
        if displacements is None:
            continue
        u = [displacements[cell[i // 2]][i % 2] for i in range(6)]
        strain = [sum(B[r][col] * u[col] for col in range(6))
                  for r in range(3)]
        stress = [sum(D[r][k] * strain[k] for k in range(3))
                  for r in range(3)]
        sxx, syy, sxy = stress
        bx = [B[0][2 * i] for i in range(3)]
        cy = [B[1][2 * i + 1] for i in range(3)]
        for i in range(3):
            for j in range(3):
                g = thickness * area * (
                    sxx * bx[i] * bx[j]
                    + sxy * (bx[i] * cy[j] + cy[i] * bx[j])
                    + syy * cy[i] * cy[j])
                for axis in (0, 1):
                    gi = free_map.get((cell[i], axis), -1)
                    gj = free_map.get((cell[j], axis), -1)
                    if gi >= 0 and gj >= 0:
                        Kg[gi][gj] += g
    return free, K, Kg


def mode_vector(result, mode, free):
    full = [0.0] * (2 * result.n_nodes)
    for node, (ux, uy) in enumerate(mode.displacements):
        full[2 * node] = ux
        full[2 * node + 1] = uy
    return [full[2 * node + axis] for node, axis in free]


class EulerCantileverBuckling(unittest.TestCase):
    """Compressed clamped-free column against Euler's critical load."""

    def solve(self, nx, n_modes=2, plane_strain=False):
        mesh = catory.rectangle(L, H, nx, 2)
        return solve_buckling_2d(
            mesh, young_Pa=E, poisson=0.0, thickness_m=T,
            plane_strain=plane_strain, fixed_dofs=clamp_xmin(mesh),
            nodal_forces=tip_forces(mesh, P_REF), n_modes=n_modes)

    def test_euler_convergence_and_bending_mode(self):
        exact = math.pi ** 2 * E * (T * H ** 3 / 12.0) / (4.0 * L ** 2)
        coarse = self.solve(8)
        fine = self.solve(16)
        self.assertEqual(coarse.n_elements, 8 * 2 * 2)
        self.assertEqual(fine.n_elements, 16 * 2 * 2)
        loads = []
        errors = []
        for result in (coarse, fine):
            mode = result.modes[0]
            load = mode.load_factor * P_REF
            loads.append(load)
            errors.append(load / exact - 1.0)
            self.assertGreater(load, exact)
            self.assertLess(mode.relative_residual, 1e-10)
        # Monotone convergence from above under mesh refinement.
        self.assertLess(loads[1], loads[0])
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[1], 0.35 * errors[0])
        # Mode 1 is a transverse bending mode, not an axial mode.
        mode = fine.modes[0]
        max_ux = max(abs(ux) for ux, _ in mode.displacements)
        max_uy = max(abs(uy) for _, uy in mode.displacements)
        self.assertGreater(max_uy, 5.0 * max_ux)
        self.assertAlmostEqual(
            max(max(abs(ux), abs(uy)) for ux, uy in mode.displacements),
            1.0, places=12)
        tip_uy = max(abs(uy) for (x, _), (_, uy) in
                     zip(fine_node_coords(), mode.displacements)
                     if abs(x - L) <= 1e-12)
        self.assertGreater(tip_uy, 0.1)
        # Prebuckling state is a uniform axial shortening.
        tip_ux = [ux for (x, _), (ux, _) in
                  zip(fine_node_coords(), fine.prebuckling_displacements)
                  if abs(x - L) <= 1e-12]
        expected_shortening = -P_REF * L / (E * T * H)
        for value in tip_ux:
            self.assertAlmostEqual(value, expected_shortening, delta=1e-9)

    def test_plane_strain_flag(self):
        result = self.solve(4, n_modes=1, plane_strain=True)
        self.assertTrue(result.plane_strain)
        self.assertEqual(len(result.modes), 1)
        self.assertGreater(result.modes[0].load_factor, 0.0)
        self.assertLess(result.modes[0].relative_residual, 1e-10)

    def test_load_scaling_invariance(self):
        mesh = catory.rectangle(L, H, 8, 2)
        fixed = clamp_xmin(mesh)
        base = solve_buckling_2d(
            mesh, young_Pa=E, poisson=0.0, thickness_m=T,
            fixed_dofs=fixed, nodal_forces=tip_forces(mesh, P_REF),
            n_modes=3)
        doubled = solve_buckling_2d(
            mesh, young_Pa=E, poisson=0.0, thickness_m=T,
            fixed_dofs=fixed, nodal_forces=tip_forces(mesh, 2.0 * P_REF),
            n_modes=3)
        for first, second in zip(base.modes, doubled.modes):
            relative = abs(2.0 * second.load_factor - first.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-12)

    def test_tension_has_no_positive_buckling_mode(self):
        mesh = catory.rectangle(L, H, 4, 2)
        with self.assertRaises(ModelError) as caught:
            solve_buckling_2d(
                mesh, young_Pa=E, poisson=0.0, thickness_m=T,
                fixed_dofs=clamp_xmin(mesh),
                nodal_forces=tip_forces(mesh, P_REF, sign=1.0),
                n_modes=1)
        self.assertIn("positive buckling modes", str(caught.exception))


def fine_node_coords():
    mesh = catory.rectangle(L, H, 16, 2)
    return mesh.points


class BucklingAlgebra(unittest.TestCase):
    """Eigenproperties, invariance, serialisation and VTU export."""

    def solve(self, mesh, n_modes=4, fixed=None, forces=None):
        if fixed is None:
            fixed = clamp_xmin(mesh)
        if forces is None:
            forces = tip_forces(mesh, P_REF)
        return solve_buckling_2d(
            mesh, young_Pa=E, poisson=0.0, thickness_m=T,
            fixed_dofs=fixed, nodal_forces=forces, n_modes=n_modes)

    def test_eigen_residuals_orthogonality_and_json(self):
        mesh = catory.rectangle(L, H, 8, 2)
        result = self.solve(mesh, n_modes=4)
        self.assertIsInstance(result, BucklingResult2D)
        self.assertIsInstance(result.modes[0], BucklingMode2D)
        self.assertEqual(len(result.modes), 4)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertTrue(all(value > 0.0 for value in factors))
        free, K, Kg = reference_system(
            mesh, E, 0.0, T, False, clamp_xmin(mesh),
            displacements=result.prebuckling_displacements)
        vectors = []
        for position, mode in enumerate(result.modes, 1):
            self.assertEqual(mode.mode_index, position)
            self.assertLess(mode.relative_residual, 1e-11)
            self.assertGreater(mode.max_displacement_m, 0.0)
            self.assertAlmostEqual(
                max(max(abs(ux), abs(uy)) for ux, uy in mode.displacements),
                1.0, places=12)
            self.assertTrue(any(abs(value) == 1.0 for ux, uy in mode.displacements
                                for value in (ux, uy)))
            phi = mode_vector(result, mode, free)
            Kphi = matvec(K, phi)
            Kgphi = matvec(Kg, phi)
            residual_vector = [a + mode.load_factor * b
                               for a, b in zip(Kphi, Kgphi)]
            denominator = norm(Kphi) + abs(mode.load_factor) * norm(Kgphi)
            independent = norm(residual_vector) / denominator
            self.assertLess(independent, 1e-10)
            vectors.append(phi)
        # K-orthogonality of distinct modes.
        Kvectors = [matvec(K, phi) for phi in vectors]
        quadratic = [dot(phi, Kphi) for phi, Kphi in zip(vectors, Kvectors)]
        for i in range(4):
            self.assertGreater(quadratic[i], 0.0)
            for j in range(i + 1, 4):
                cross = dot(vectors[j], Kvectors[i])
                bound = 1e-9 * math.sqrt(quadratic[i] * quadratic[j])
                self.assertLess(abs(cross), bound)
        payload = result.to_dict()
        encoded = json.dumps(payload, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["n_nodes"], result.n_nodes)
        self.assertEqual(decoded["n_elements"], result.n_elements)
        self.assertEqual(decoded["n_free_dofs"], result.n_free_dofs)
        self.assertFalse(decoded["plane_strain"])
        self.assertEqual(len(decoded["modes"]), 4)
        self.assertEqual(
            len(decoded["prebuckling_displacements"]), result.n_nodes)

    def test_cyclic_cell_permutation_and_geometric_scale(self):
        mesh = catory.rectangle(L, H, 4, 2)
        base = self.solve(mesh, n_modes=2)
        cells = [(cell[1], cell[2], cell[0]) for cell in mesh.cells]
        rotated = catory.Mesh(mesh.points, cells)
        permuted = self.solve(rotated, n_modes=2)
        for first, second in zip(base.modes, permuted.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-9)
        # Scale geometry and thickness by s and loads by s^2: factors unchanged.
        s = 2.5
        scaled_mesh = catory.Mesh(
            [(s * x, s * y) for x, y in mesh.points], mesh.cells)
        scaled_forces = {
            (node, axis): s * s * value
            for (node, axis), value in tip_forces(mesh, P_REF).items()
        }
        scaled = solve_buckling_2d(
            scaled_mesh, young_Pa=E, poisson=0.0, thickness_m=s * T,
            fixed_dofs=clamp_xmin(scaled_mesh),
            nodal_forces=scaled_forces, n_modes=2)
        for first, second in zip(base.modes, scaled.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-9)

    def test_vtu_export_and_symlink_refusal(self):
        mesh = catory.rectangle(L, H, 4, 2)
        result = self.solve(mesh, n_modes=2)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            target = directory / "buckling.vtu"
            result.write_vtu(mesh, target, mode_index=1)
            root = ET.parse(target).getroot()
            self.assertEqual(root.tag, "VTKFile")
            names = {element.get("Name")
                     for element in root.iter("DataArray")}
            self.assertIn("mode_displacement_m", names)
            self.assertIn("points", names)
            fields = {
                element.get("Name"): float(element.text)
                for element in root.iter("DataArray")
                if element.get("Name") == "load_factor"
            }
            self.assertAlmostEqual(
                fields["load_factor"], result.modes[0].load_factor, places=12)

            file_link = directory / "link.vtu"
            file_link.symlink_to(directory / "missing.vtu")
            with self.assertRaises(ModelError):
                result.write_vtu(mesh, file_link)
            self.assertFalse((directory / "missing.vtu").exists())

            real_dir = directory / "real"
            real_dir.mkdir()
            link_dir = directory / "linked"
            link_dir.symlink_to(real_dir, target_is_directory=True)
            with self.assertRaises(ModelError):
                result.write_vtu(mesh, link_dir / "out.vtu")
            self.assertFalse((real_dir / "out.vtu").exists())
            with self.assertRaises(ModelError):
                result.write_vtu(mesh, directory / "ok.vtu", mode_index=3)
            with self.assertRaises(ModelError):
                result.write_vtu(mesh, directory / "ok.vtu", mode_index=True)


class BucklingRefusals(unittest.TestCase):
    """Eager ModelError validation of every public input."""

    def setUp(self):
        self.mesh = catory.rectangle(L, H, 4, 2)
        self.fixed = clamp_xmin(self.mesh)
        self.forces = tip_forces(self.mesh, P_REF)

    def solve(self, mesh=None, **overrides):
        arguments = dict(
            young_Pa=E, poisson=0.0, thickness_m=T,
            fixed_dofs=self.fixed, nodal_forces=self.forces, n_modes=2)
        arguments.update(overrides)
        return solve_buckling_2d(
            self.mesh if mesh is None else mesh, **arguments)

    def test_invalid_mesh_and_material(self):
        with self.assertRaises(ModelError):
            self.solve(mesh="not a mesh")
        with self.assertRaises(ModelError):
            self.solve(mesh=catory.box(1.0, 1.0, 1.0, 1, 1, 1))
        collapsed = catory.rectangle(1.0, H, 2, 1)
        collapsed.points[1] = collapsed.points[0]
        with self.assertRaises(ModelError):
            solve_buckling_2d(
                collapsed, young_Pa=E, poisson=0.0, thickness_m=T,
                fixed_dofs=[(0, "x"), (0, "y")],
                nodal_forces={(2, "x"): -1.0}, n_modes=1)
        invalid = (
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", 10 ** 5000), ("young_Pa", True),
            ("thickness_m", 0.0), ("thickness_m", -1.0),
            ("thickness_m", float("inf")), ("thickness_m", False),
            ("thickness_m", 10 ** 5000),
            ("poisson", -1.0), ("poisson", 0.5), ("poisson", 2.0),
            ("poisson", math.nextafter(0.5, 0.0)),
            ("poisson", math.nextafter(-1.0, 0.0)),
            ("poisson", float("nan")), ("poisson", float("inf")),
            ("poisson", True),
            ("tol", 0.0), ("tol", -1.0), ("tol", 1.5),
            ("tol", float("nan")), ("tol", float("inf")),
            ("tol", True), ("tol", 10 ** 5000),
            ("plane_strain", 0), ("plane_strain", 1),
            ("plane_strain", "yes"))
        for position, (key, value) in enumerate(invalid):
            with self.subTest(case=position, key=key):
                with self.assertRaises(ModelError):
                    self.solve(**{key: value})

    def test_invalid_mode_count_and_dof_limit(self):
        for position, value in enumerate((True, 0, -1, 2.0, "2", 10 ** 5000)):
            with self.subTest(case=position):
                with self.assertRaises(ModelError):
                    self.solve(n_modes=value)
        with self.assertRaises(ModelError):
            self.solve(n_modes=25)
        # All DOFs fixed.
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in ("x", "y")]
        with self.assertRaises(ModelError):
            self.solve(fixed_dofs=all_fixed)
        # Above the 240 free DOF dense limit.
        large = catory.rectangle(1.0, H, 20, 6)
        with self.assertRaises(ModelError):
            solve_buckling_2d(
                large, young_Pa=E, poisson=0.0, thickness_m=T,
                fixed_dofs=clamp_xmin(large),
                nodal_forces=tip_forces(large, P_REF), n_modes=1)

    def test_invalid_supports_and_forces(self):
        bad_fixed = (
            {(0, "x"): 1e-9},
            {(0, "x"): True},
            "xy",
            [(0, "x", 0)],
            [(0, "z")],
            [(0, 2)],
            [(True, "x")],
            [(10 ** 5000, "x")],
            [(0, 10 ** 5000)],
        )
        for position, fixed_dofs in enumerate(bad_fixed):
            with self.subTest(case=position):
                with self.assertRaises(ModelError):
                    solve_buckling_2d(
                        self.mesh, young_Pa=E, poisson=0.0, thickness_m=T,
                        fixed_dofs=fixed_dofs, nodal_forces=self.forces,
                        n_modes=1)
        bad_forces = (
            {},
            {(0, "x"): 0.0},
            {(0, "x"): 0.0, (1, "y"): 0.0},
            {"not": "a mapping"},
            [(0, "x", -1.0)],
            {(0, "z"): -1.0},
            {(True, "x"): -1.0},
            {(2, "x"): float("nan")},
            {(2, "x"): float("inf")},
            {(2, "x"): 10 ** 5000},
            {(2, "x"): True},
            {(2, "x"): 1e308, (2, 0): 1e308},
        )
        for position, nodal_forces in enumerate(bad_forces):
            with self.subTest(case=position):
                with self.assertRaises(ModelError):
                    self.solve(nodal_forces=nodal_forces)
        # A force applied only on fixed DOFs leaves the free load zero.
        with self.assertRaises(ModelError):
            self.solve(nodal_forces={(0, "x"): 1.0})

    def test_mechanism_is_refused(self):
        for fixed_dofs in ((), [(0, "x")]):
            with self.subTest(fixed_dofs=fixed_dofs):
                with self.assertRaises(ModelError):
                    self.solve(fixed_dofs=fixed_dofs)
        with self.assertRaises(ModelError):
            self.solve(
                fixed_dofs=[(0, "x"), (0, "y")],
                nodal_forces={(len(self.mesh.points) - 1, "x"): -1.0},
                n_modes=1)

    def test_matvec_overflow_scaled_residual_and_tol_one(self):
        from catory.buckling2d import _mode_residual
        tri = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        fixed = [(0, "x"), (0, "y"), (1, "y"), (2, "x")]
        with self.assertRaises(catory.SolveFailed):
            solve_buckling_2d(
                tri, young_Pa=10.0, poisson=0.49, thickness_m=1.0,
                plane_strain=True, fixed_dofs=fixed,
                nodal_forces={(1, "x"): -1e307, (2, "y"): 1e307},
                n_modes=1)
        # Residual denominator near f64 max must not overflow to 0.
        res = _mode_residual([1.0], 1.0, [[8.9e307]], [[-9.2e307]])
        self.assertAlmostEqual(res, 0.3 / 18.1, delta=1e-12)
        # Positive mode threshold must not depend on coarse user tol=1.
        default_res = solve_buckling_2d(
            tri, young_Pa=10.0, poisson=0.0, thickness_m=1.0,
            fixed_dofs=[(0, "x"), (0, "y"), (1, "y"), (2, "x"), (2, "y")],
            nodal_forces={(1, "x"): -1.0}, n_modes=1)
        coarse_res = solve_buckling_2d(
            tri, young_Pa=10.0, poisson=0.0, thickness_m=1.0,
            fixed_dofs=[(0, "x"), (0, "y"), (1, "y"), (2, "x"), (2, "y")],
            nodal_forces={(1, "x"): -1.0}, n_modes=1, tol=1.0)
        self.assertAlmostEqual(
            coarse_res.modes[0].load_factor,
            default_res.modes[0].load_factor,
            delta=1e-12)


if __name__ == "__main__":
    unittest.main()
