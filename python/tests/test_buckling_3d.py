"""3D T4 linear buckling: Euler column, algebra, VTU and refusals."""

from itertools import combinations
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
from catory.buckling3d import (BucklingMode3D, BucklingResult3D,  # noqa: E402
                               solve_buckling_3d)
from catory.errors import ModelError  # noqa: E402


L = 1.0
A = 0.1
E = 210e9
P_REF = 1000.0
EXACT = math.pi ** 2 * E * (A ** 4 / 12.0) / (4.0 * L ** 2)


def clamp_zmin(mesh):
    return [(node, axis) for node, (_, _, z) in enumerate(mesh.points)
            if abs(z) <= 1e-12 for axis in ("x", "y", "z")]


def top_face_weights(mesh, length=L):
    """Consistent nodal weights of a uniform traction on the z = length face."""
    weights = {node: 0.0 for node, (_, _, z) in enumerate(mesh.points)
               if abs(z - length) <= 1e-12}
    for cell in mesh.cells:
        for facet in combinations(cell, 3):
            points = [mesh.points[node] for node in facet]
            if not all(abs(point[2] - length) <= 1e-12 for point in points):
                continue
            (x1, y1, _), (x2, y2, _), (x3, y3, _) = points
            area = 0.5 * abs((x2 - x1) * (y3 - y1)
                             - (x3 - x1) * (y2 - y1))
            for node in facet:
                weights[node] += area / 3.0
    total = sum(weights.values())
    return {node: value / total for node, value in weights.items()}


def tip_forces(mesh, total, length=L, sign=-1.0):
    """Consistent nodal z forces for a uniform traction on the top face."""
    return {
        (node, "z"): sign * total * weight
        for node, weight in top_face_weights(mesh, length).items()
    }


def det6(p0, p1, p2, p3):
    e1 = [p1[i] - p0[i] for i in range(3)]
    e2 = [p2[i] - p0[i] for i in range(3)]
    e3 = [p3[i] - p0[i] for i in range(3)]
    return (
        e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
        - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
        + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])
    )


def symmetric_column(a, length, nz):
    """Four-fold symmetric layered T4 column with a centre node per layer."""
    points = []
    layers = []
    for k in range(nz + 1):
        z = length * k / nz
        base = len(points)
        layers.append(base)
        points.append((0.0, 0.0, z))
        points.extend([
            (0.5 * a, 0.5 * a, z),
            (-0.5 * a, 0.5 * a, z),
            (-0.5 * a, -0.5 * a, z),
            (0.5 * a, -0.5 * a, z),
        ])
    cells = []
    for k in range(nz):
        bottom = layers[k]
        top = layers[k + 1]
        for i in range(4):
            j = (i + 1) % 4
            b0, b1, b2 = bottom, bottom + 1 + i, bottom + 1 + j
            t0, t1, t2 = top, top + 1 + i, top + 1 + j
            for tet in ((b0, b1, b2, t1), (b0, b2, t1, t2),
                        (b0, t1, t2, t0)):
                if det6(*(points[n] for n in tet)) < 0.0:
                    tet = (tet[0], tet[2], tet[1], tet[3])
                cells.append(tet)
    return catory.Mesh(points, cells)


def matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def norm(vector):
    return math.hypot(*vector) if vector else 0.0


def reference_system(mesh, young, poisson, fixed, displacements=None):
    """Independent T4 assembly of K_ff and, from stresses, K_g_ff."""
    free = []
    free_map = {}
    fixed_set = set(fixed)
    for node in range(len(mesh.points)):
        for axis, name in enumerate("xyz"):
            if (node, name) in fixed_set:
                continue
            free_map[(node, axis)] = len(free)
            free.append((node, axis))
    n = len(free)
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    D = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            D[i][j] = lam if i != j else lam + 2.0 * mu
    for i in range(3, 6):
        D[i][i] = mu
    K = [[0.0] * n for _ in range(n)]
    Kg = [[0.0] * n for _ in range(n)] if displacements is not None else None
    for cell in mesh.cells:
        points = [mesh.points[node] for node in cell]
        e1 = [points[1][i] - points[0][i] for i in range(3)]
        e2 = [points[2][i] - points[0][i] for i in range(3)]
        e3 = [points[3][i] - points[0][i] for i in range(3)]
        det = (
            e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
            - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
            + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])
        )
        volume = abs(det) / 6.0

        def cross(u, v):
            return (u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0])

        g1 = tuple(value / det for value in cross(e2, e3))
        g2 = tuple(value / det for value in cross(e3, e1))
        g3 = tuple(value / det for value in cross(e1, e2))
        g0 = tuple(-(g1[i] + g2[i] + g3[i]) for i in range(3))
        gradients = [g0, g1, g2, g3]
        B = [[0.0] * 12 for _ in range(6)]
        for i, (bx, cy, dz) in enumerate(gradients):
            B[0][3 * i] = bx
            B[1][3 * i + 1] = cy
            B[2][3 * i + 2] = dz
            B[3][3 * i] = cy
            B[3][3 * i + 1] = bx
            B[4][3 * i + 1] = dz
            B[4][3 * i + 2] = cy
            B[5][3 * i + 2] = bx
            B[5][3 * i] = dz
        DB = [[sum(D[r][k] * B[k][col] for k in range(6))
               for col in range(12)] for r in range(6)]
        dofs = [free_map.get((cell[i // 3], i % 3), -1)
                for i in range(12)]
        for i in range(12):
            if dofs[i] < 0:
                continue
            for j in range(12):
                if dofs[j] < 0:
                    continue
                K[dofs[i]][dofs[j]] += volume * sum(
                    B[r][i] * DB[r][j] for r in range(6))
        if displacements is None:
            continue
        u = [displacements[cell[i // 3]][i % 3] for i in range(12)]
        strain = [sum(B[r][col] * u[col] for col in range(12))
                  for r in range(6)]
        stress = [sum(D[r][k] * strain[k] for k in range(6))
                  for r in range(6)]
        sxx, syy, szz, sxy, syz, szx = stress
        S = ((sxx, sxy, szx), (sxy, syy, syz), (szx, syz, szz))
        for i in range(4):
            gi = gradients[i]
            for j in range(4):
                gj = gradients[j]
                sg = [sum(S[r][c] * gj[c] for c in range(3))
                      for r in range(3)]
                g = volume * sum(gi[r] * sg[r] for r in range(3))
                for axis in range(3):
                    gi_index = free_map.get((cell[i], axis), -1)
                    gj_index = free_map.get((cell[j], axis), -1)
                    if gi_index >= 0 and gj_index >= 0:
                        Kg[gi_index][gj_index] += g
    return free, K, Kg


def mode_vector(result, mode, free):
    full = [0.0] * (3 * result.n_nodes)
    for node, (ux, uy, uz) in enumerate(mode.displacements):
        full[3 * node] = ux
        full[3 * node + 1] = uy
        full[3 * node + 2] = uz
    return [full[3 * node + axis] for node, axis in free]


class EulerCantileverBuckling3D(unittest.TestCase):
    """Compressed clamped-free 3D column against Euler's critical load."""

    def solve(self, nz, n_modes=4):
        mesh = catory.box(A, A, L, 1, 1, nz)
        return mesh, solve_buckling_3d(
            mesh, young_Pa=E, poisson=0.0,
            fixed_dofs=clamp_zmin(mesh),
            nodal_forces=tip_forces(mesh, P_REF), n_modes=n_modes)

    def test_euler_convergence_and_bending_modes(self):
        coarse_mesh, coarse = self.solve(3)
        fine_mesh, fine = self.solve(6)
        self.assertEqual(coarse.n_elements, 6 * 3)
        self.assertEqual(fine.n_elements, 6 * 6)
        for result in (coarse, fine):
            for mode in result.modes[:2]:
                load = mode.load_factor * P_REF
                self.assertGreater(load, EXACT)
                self.assertLess(mode.relative_residual, 1e-10)
        loads = []
        errors = []
        for mode_number in (0, 1):
            coarse_load = coarse.modes[mode_number].load_factor * P_REF
            fine_load = fine.modes[mode_number].load_factor * P_REF
            loads.append((coarse_load, fine_load))
            errors.append((coarse_load / EXACT - 1.0,
                           fine_load / EXACT - 1.0))
            self.assertLess(fine_load, coarse_load)
            self.assertLess(errors[-1][1], errors[-1][0])
            self.assertLess(errors[-1][1], 0.5 * errors[-1][0])
        # Preserve the expected bending character of the first two modes.
        for mode in fine.modes[:2]:
            max_ux = max(abs(ux) for ux, _, _ in mode.displacements)
            max_uy = max(abs(uy) for _, uy, _ in mode.displacements)
            max_uz = max(abs(uz) for _, _, uz in mode.displacements)
            self.assertGreater(max(max_ux, max_uy), 3.0 * max_uz)
            self.assertAlmostEqual(
                max(max(abs(ux), abs(uy), abs(uz))
                    for ux, uy, uz in mode.displacements),
                1.0, places=12)
            self.assertGreater(mode.max_displacement_m, 0.0)
        # Prebuckling state is a uniform axial shortening.
        expected_shortening = -P_REF * L / (E * A * A)
        for (x, y, z), (ux, uy, uz) in zip(
                fine_mesh.points, fine.prebuckling_displacements):
            if abs(z - L) <= 1e-12:
                self.assertAlmostEqual(uz, expected_shortening, delta=1e-11)
                self.assertAlmostEqual(ux, 0.0, delta=1e-11)
                self.assertAlmostEqual(uy, 0.0, delta=1e-11)

    def test_symmetric_column_degenerate_pair(self):
        # The 1x1 box tetrahedralisation has a preferred diagonal; a
        # four-fold symmetric cross-section exposes the exact X/Y degeneracy.
        def solve_symmetric(nz):
            mesh = symmetric_column(A, L, nz)
            return solve_buckling_3d(
                mesh, young_Pa=E, poisson=0.0,
                fixed_dofs=clamp_zmin(mesh),
                nodal_forces=tip_forces(mesh, P_REF), n_modes=2)

        coarse = solve_symmetric(3)
        fine = solve_symmetric(6)
        for result in (coarse, fine):
            first, second = result.modes
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-9)
            for mode in (first, second):
                max_ux = max(abs(ux) for ux, _, _ in mode.displacements)
                max_uy = max(abs(uy) for _, uy, _ in mode.displacements)
                max_uz = max(abs(uz) for _, _, uz in mode.displacements)
                self.assertGreater(max(max_ux, max_uy), 3.0 * max_uz)
        coarse_load = coarse.modes[0].load_factor * P_REF
        fine_load = fine.modes[0].load_factor * P_REF
        self.assertGreater(fine_load, EXACT)
        self.assertLess(fine_load, coarse_load)
        self.assertLess(fine_load / EXACT - 1.0,
                        0.5 * (coarse_load / EXACT - 1.0))

    def test_load_scaling_invariance(self):
        mesh = catory.box(A, A, L, 1, 1, 3)
        fixed = clamp_zmin(mesh)
        base = solve_buckling_3d(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=tip_forces(mesh, P_REF), n_modes=3)
        doubled = solve_buckling_3d(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=tip_forces(mesh, 2.0 * P_REF), n_modes=3)
        for first, second in zip(base.modes, doubled.modes):
            relative = abs(2.0 * second.load_factor - first.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-12)

    def test_tension_has_no_positive_buckling_mode(self):
        mesh = catory.box(A, A, L, 1, 1, 2)
        with self.assertRaises(ModelError) as caught:
            solve_buckling_3d(
                mesh, young_Pa=E, poisson=0.0,
                fixed_dofs=clamp_zmin(mesh),
                nodal_forces=tip_forces(mesh, P_REF, sign=1.0),
                n_modes=1)
        self.assertIn("positive buckling modes", str(caught.exception))


class BucklingAlgebra3D(unittest.TestCase):
    """Eigenproperties, invariance, serialisation and VTU export."""

    def solve(self, mesh, n_modes=4, fixed=None, forces=None):
        if fixed is None:
            fixed = clamp_zmin(mesh)
        if forces is None:
            forces = tip_forces(mesh, P_REF)
        return solve_buckling_3d(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=n_modes)

    def test_eigen_residuals_orthogonality_and_json(self):
        mesh = catory.box(A, A, L, 1, 1, 3)
        result = self.solve(mesh, n_modes=4)
        self.assertIsInstance(result, BucklingResult3D)
        self.assertIsInstance(result.modes[0], BucklingMode3D)
        self.assertEqual(len(result.modes), 4)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertTrue(all(value > 0.0 for value in factors))
        free, K, Kg = reference_system(
            mesh, E, 0.0, clamp_zmin(mesh),
            displacements=result.prebuckling_displacements)
        vectors = []
        for position, mode in enumerate(result.modes, 1):
            self.assertEqual(mode.mode_index, position)
            self.assertLess(mode.relative_residual, 1e-11)
            self.assertGreater(mode.max_displacement_m, 0.0)
            self.assertAlmostEqual(
                max(max(abs(ux), abs(uy), abs(uz))
                    for ux, uy, uz in mode.displacements),
                1.0, places=12)
            self.assertTrue(any(
                abs(value) == 1.0
                for ux, uy, uz in mode.displacements
                for value in (ux, uy, uz)))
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
        self.assertEqual(len(decoded["modes"]), 4)
        self.assertEqual(
            len(decoded["prebuckling_displacements"]), result.n_nodes)
        self.assertEqual(
            len(decoded["modes"][0]["displacements"]), result.n_nodes)
        self.assertEqual(len(decoded["modes"][0]["displacements"][0]), 3)

    def test_cyclic_cell_permutation_and_geometric_scale(self):
        mesh = catory.box(A, A, L, 1, 1, 2)
        base = self.solve(mesh, n_modes=2)
        cells = [(cell[1], cell[2], cell[0], cell[3])
                 for cell in mesh.cells]
        rotated = catory.Mesh(mesh.points, cells)
        permuted = self.solve(rotated, n_modes=2)
        for first, second in zip(base.modes, permuted.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-9)
        # Scale geometry by s and loads by s^2: factors unchanged.
        s = 2.5
        scaled_mesh = catory.Mesh(
            [(s * x, s * y, s * z) for x, y, z in mesh.points],
            mesh.cells)
        scaled_forces = {
            (node, axis): s * s * value
            for (node, axis), value in tip_forces(mesh, P_REF).items()
        }
        scaled = solve_buckling_3d(
            scaled_mesh, young_Pa=E, poisson=0.0,
            fixed_dofs=clamp_zmin(scaled_mesh),
            nodal_forces=scaled_forces, n_modes=2)
        for first, second in zip(base.modes, scaled.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-9)

    def test_vtu_export_and_symlink_refusal(self):
        mesh = catory.box(A, A, L, 1, 1, 2)
        result = self.solve(mesh, n_modes=2)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            target = directory / "buckling3d.vtu"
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
                if element.get("Name") in ("load_factor", "mode_index")
            }
            self.assertAlmostEqual(
                fields["load_factor"], result.modes[0].load_factor,
                places=12)
            self.assertAlmostEqual(fields["mode_index"], 1.0, places=12)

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
            nested = real_dir / "sub"
            nested.mkdir()
            with self.assertRaises(ModelError):
                result.write_vtu(mesh, link_dir / "sub" / "deep.vtu")
            self.assertFalse((nested / "deep.vtu").exists())
            with self.assertRaises(ModelError):
                result.write_vtu(mesh, directory / "ok.vtu", mode_index=3)
            with self.assertRaises(ModelError):
                result.write_vtu(mesh, directory / "ok.vtu", mode_index=True)
            with self.assertRaises(ModelError):
                result.write_vtu(
                    catory.rectangle(L, A, 2, 1), directory / "ok.vtu")
            with self.assertRaises(ModelError):
                result.write_vtu(mesh, directory / "ok.vtu", mode_index=2.0)


class BucklingRefusals3D(unittest.TestCase):
    """Eager ModelError validation of every public input."""

    def setUp(self):
        self.mesh = catory.box(A, A, L, 1, 1, 2)
        self.fixed = clamp_zmin(self.mesh)
        self.forces = tip_forces(self.mesh, P_REF)

    def solve(self, mesh=None, **overrides):
        arguments = dict(
            young_Pa=E, poisson=0.0, fixed_dofs=self.fixed,
            nodal_forces=self.forces, n_modes=2)
        arguments.update(overrides)
        return solve_buckling_3d(
            self.mesh if mesh is None else mesh, **arguments)

    def test_invalid_mesh_and_material(self):
        with self.assertRaises(ModelError):
            self.solve(mesh="not a mesh")
        with self.assertRaises(ModelError):
            self.solve(mesh=catory.rectangle(L, A, 2, 1))
        tet = catory.Mesh(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            [(0, 1, 2, 3)])
        tet.points[2] = tet.points[0]
        with self.assertRaises(ModelError):
            solve_buckling_3d(
                tet, young_Pa=E, poisson=0.0,
                fixed_dofs=[(0, "x")], nodal_forces={(1, "x"): -1.0},
                n_modes=1)
        invalid = (
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", 10 ** 5000), ("young_Pa", True),
            ("poisson", -1.0), ("poisson", 0.5), ("poisson", 2.0),
            ("poisson", math.nextafter(0.5, 0.0)),
            ("poisson", math.nextafter(-1.0, 0.0)),
            ("poisson", float("nan")), ("poisson", float("inf")),
            ("poisson", True),
            ("tol", 0.0), ("tol", -1.0), ("tol", 1.5),
            ("tol", float("nan")), ("tol", float("inf")),
            ("tol", True), ("tol", 10 ** 5000),
        )
        for position, (key, value) in enumerate(invalid):
            with self.subTest(case=position, key=key):
                with self.assertRaises(ModelError):
                    self.solve(**{key: value})

    def test_invalid_mode_count_and_dof_limit(self):
        for position, value in enumerate(
                (True, 0, -1, 2.0, "2", 10 ** 5000)):
            with self.subTest(case=position):
                with self.assertRaises(ModelError):
                    self.solve(n_modes=value)
        with self.assertRaises(ModelError):
            self.solve(n_modes=25)
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in ("x", "y", "z")]
        with self.assertRaises(ModelError):
            self.solve(fixed_dofs=all_fixed)
        # Above the 240 free DOF dense limit.
        large = catory.box(A, A, L, 1, 1, 21)
        with self.assertRaises(ModelError):
            solve_buckling_3d(
                large, young_Pa=E, poisson=0.0,
                fixed_dofs=clamp_zmin(large),
                nodal_forces=tip_forces(large, P_REF), n_modes=1)

    def test_invalid_supports_and_forces(self):
        bad_fixed = (
            {(0, "x"): 1e-9},
            {(0, "x"): True},
            {(0, "x"): float("nan")},
            {(0, "x"): 10 ** 5000},
            "xyz",
            [(0, "x", 0)],
            [(0, "w")],
            [(0, 3)],
            [(True, "x")],
            [(10 ** 5000, "x")],
            [(0, 10 ** 5000)],
            [(0, True)],
        )
        for position, fixed_dofs in enumerate(bad_fixed):
            with self.subTest(case=position):
                with self.assertRaises(ModelError):
                    self.solve(fixed_dofs=fixed_dofs)
        bad_forces = (
            {},
            {(0, "z"): 0.0},
            {(0, "z"): 0.0, (1, "z"): 0.0},
            "not a mapping",
            [(0, "z", -1.0)],
            {(0, "w"): -1.0},
            {(True, "z"): -1.0},
            {(2, "z"): float("nan")},
            {(2, "z"): float("inf")},
            {(2, "z"): 10 ** 5000},
            {(2, "z"): True},
            {(2, "z"): 1e308, (2, 0): 1e308},
            {(10 ** 5000, "z"): -1.0},
        )
        for position, nodal_forces in enumerate(bad_forces):
            with self.subTest(case=position):
                with self.assertRaises(ModelError):
                    self.solve(nodal_forces=nodal_forces)
        # A force applied only on fixed DOFs leaves the free load zero.
        with self.assertRaises(ModelError):
            self.solve(nodal_forces={(0, "z"): 1.0})

    def test_mechanism_is_refused(self):
        for fixed_dofs in ((), [(0, "x")],
                           [(0, "x"), (0, "y"), (0, "z")]):
            with self.subTest(fixed_dofs=fixed_dofs):
                with self.assertRaises(ModelError):
                    self.solve(fixed_dofs=fixed_dofs)
        # The mechanism check must not depend on the user tolerance.
        with self.assertRaises(ModelError):
            self.solve(fixed_dofs=(), tol=1.0)

    def test_matvec_overflow_scaled_residual_and_tol_one(self):
        from catory.buckling3d import _dot, _matvec, _mode_residual
        tet = catory.Mesh(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            [(0, 1, 2, 3)])
        axes = ("x", "y", "z")
        fixed_two = [
            (node, axis) for node in range(4) for axis in axes
            if not ((node == 1 and axis == "x")
                    or (node == 2 and axis == "y"))
        ]
        with self.assertRaises(catory.SolveFailed):
            solve_buckling_3d(
                tet, young_Pa=10.0, poisson=0.49,
                fixed_dofs=fixed_two,
                nodal_forces={(1, "x"): -1e307, (2, "y"): 1e307},
                n_modes=1)
        with self.assertRaises(catory.SolveFailed):
            _matvec([[1e308]], [1e308])
        with self.assertRaises(catory.SolveFailed):
            _dot([1e308], [1e308])
        # Residual denominator near f64 max must not overflow to 0.
        res = _mode_residual([1.0], 1.0, [[8.9e307]], [[-9.2e307]])
        self.assertAlmostEqual(res, 0.3 / 18.1, delta=1e-12)
        # Positive mode threshold must not depend on coarse user tol=1.
        fixed_one = [
            (node, axis) for node in range(4) for axis in axes
            if not (node == 1 and axis == "x")
        ]
        default_res = solve_buckling_3d(
            tet, young_Pa=10.0, poisson=0.0,
            fixed_dofs=fixed_one, nodal_forces={(1, "x"): -1.0},
            n_modes=1)
        coarse_res = solve_buckling_3d(
            tet, young_Pa=10.0, poisson=0.0,
            fixed_dofs=fixed_one, nodal_forces={(1, "x"): -1.0},
            n_modes=1, tol=1.0)
        self.assertAlmostEqual(
            coarse_res.modes[0].load_factor,
            default_res.modes[0].load_factor,
            delta=1e-12)
        self.assertLess(coarse_res.modes[0].relative_residual, 1e-10)

    def test_astra_regressions_spectral_order_residual_and_fsum_overflow(self):
        from catory.buckling3d import _scaled_relative_residual
        tet = catory.Mesh(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            [(0, 1, 2, 3)])
        fixed = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        forces = {(1, 0): -1.0, (2, 0): 5.0, (2, 1): 9.0,
                  (3, 0): -1.0, (3, 1): -7.0}
        ref = solve_buckling_3d(
            tet, young_Pa=100.0, poisson=0.3,
            fixed_dofs=fixed, nodal_forces=forces, n_modes=1)
        coarse = solve_buckling_3d(
            tet, young_Pa=100.0, poisson=0.3,
            fixed_dofs=fixed, nodal_forces=forces, n_modes=1, tol=1.0)
        self.assertAlmostEqual(
            coarse.modes[0].load_factor, ref.modes[0].load_factor, delta=1e-10)
        # Pre-scaled residual must return 0.0, never inf, on [1.5e308, 1.5e308].
        self.assertEqual(
            _scaled_relative_residual([1.5e308, 1.5e308], -1.0, [1.5e308, 1.5e308]),
            0.0)
        # Extremely flat tet causing fsum overflow in _element_stiffness -> ModelError.
        flat_tet = catory.Mesh(
            [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0),
             (1.0, -1.0, 0.0), (0.0, 0.0, 8.7e-155)],
            [(0, 1, 2, 3)])
        with self.assertRaises(ModelError):
            solve_buckling_3d(
                flat_tet, young_Pa=100.0, poisson=0.3,
                fixed_dofs=fixed, nodal_forces={(3, 2): -1.0}, n_modes=1)


if __name__ == "__main__":
    unittest.main()
