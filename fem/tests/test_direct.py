"""`--direct` of the built plane, solid and thermal binaries. Expected values are
closed-form fields that linear triangles and tetrahedra represent exactly."""

import unittest

import meshes

REL = 1e-8
NU = 0.3
MESHES = {2: ((8, 4), (2.0, 1.0)), 3: ((6, 3, 3), (2.0, 1.0, 1.0))}
MECHANICAL = {2: "plane", 3: "solid"}


class Common(unittest.TestCase):
    def solve(self, solver, text, *flags):
        done = meshes.run(solver, text, *flags)
        self.assertEqual(done.returncode, 0, done.stderr)
        rows, info = meshes.parse(done.stdout)
        self.assertEqual(info["method"], "ldlt" if flags else "cg")
        self.assertLessEqual(info["relative_residual"], 1e-8)
        return rows, info

    def close(self, got, want, scale):
        self.assertEqual(len(got), len(want))
        for x, y in zip(got, want):
            self.assertLessEqual(abs(x - y), REL * scale)

    def refused(self, solver, text, status, message, *flags):
        done = meshes.run(solver, text, *flags)
        self.assertEqual((done.returncode, done.stdout), (status, ""), done.stderr)
        self.assertIn(message, done.stderr)


class Analytical(Common):
    def test_uniaxial_tension_across_scales(self):
        """u = s x / E and v = -nu s y / E. Loads follow E, so the field stays put
        while the stiffness spans the f64 range."""
        for dim, (cells, sides) in MESHES.items():
            nodes, elements = meshes.box(cells, sides)
            fixes = {(i, a): 0.0 for i, p in enumerate(nodes) for a in range(dim) if p[a] == 0}
            for e in (210e9, 1e300, 1e-290):
                strain = 1e-3
                area = sides[1] * (0.01 if dim == 2 else sides[2])
                loads = meshes.traction(nodes, elements, sides[0], e * strain * area)
                text = meshes.mechanical(nodes, elements, fixes, {(n, 0): f for n, f in loads.items()}, e=e)
                want = [v for p in nodes
                        for v in [strain * p[0]] + [-NU * strain * c for c in p[1:]]]
                for flags in ((), ("--direct",)):
                    with self.subTest(dim=dim, e=e, flags=flags):
                        rows, _ = self.solve(MECHANICAL[dim], text, *flags)
                        got = meshes.primary(MECHANICAL[dim], rows, dim)
                        self.close(got, want, strain * sides[0])

    def test_prescribed_linear_displacement(self):
        """Patch test: a linear field held on the boundary holds inside."""
        for dim, (cells, sides) in MESHES.items():
            nodes, elements = meshes.box(cells, sides)
            field = [[1e-4 * (1 + a + b) * (-1) ** b for b in range(dim)] for a in range(dim)]
            exact = [[sum(field[a][b] * p[b] for b in range(dim)) for a in range(dim)] for p in nodes]
            fixes = {(i, a): exact[i][a] for i, p in enumerate(nodes) for a in range(dim)
                     if any(p[b] in (0, sides[b]) for b in range(dim))}
            rows, info = self.solve(MECHANICAL[dim], meshes.mechanical(nodes, elements, fixes, {}), "--direct")
            want = [v for row in exact for v in row]
            self.close(meshes.primary(MECHANICAL[dim], rows, dim), want, max(map(abs, want)))
            self.assertGreater(info["factor_bytes"], 0)

    def test_thermal_linear_profile_across_scales(self):
        for dim, (cells, sides) in MESHES.items():
            nodes, elements = meshes.box(cells, sides)
            for k, low, high in ((15.0, 20.0, 80.0), (1e300, -1.0, 1.0), (1e-290, 1e200, 3e200),
                                 (15.0, 1e9, 1e9 + 1)):
                held = {i: low if p[0] == 0 else high for i, p in enumerate(nodes) if p[0] in (0, sides[0])}
                with self.subTest(dim=dim, k=k, low=low):
                    rows, _ = self.solve("thermal", meshes.thermal(nodes, elements, held, k=k), "--direct")
                    want = [low + (high - low) * p[0] / sides[0] for p in nodes]
                    self.close(meshes.primary("thermal", rows, dim), want, high - low)


class AgainstConjugateGradient(Common):
    def test_same_field_on_2d_and_3d_problems(self):
        for dim, (cells, sides) in MESHES.items():
            for solver, text in ((MECHANICAL[dim], meshes.cantilever(cells, sides)),
                                 ("thermal", meshes.heated(cells, sides))):
                with self.subTest(solver=solver, dim=dim):
                    cg = meshes.primary(solver, self.solve(solver, text)[0], dim)
                    ldlt = meshes.primary(solver, self.solve(solver, text, "--direct")[0], dim)
                    self.assertLessEqual(meshes.difference(cg, ldlt), 1e-7)

    def test_thermal_systems_are_factorized_apart(self):
        """Two bodies: the reported factor is the larger one, not their sum."""
        nodes, elements = meshes.box((4, 4), (1.0, 1.0))
        held = {i: 0.0 for i, p in enumerate(nodes) if p[0] == 0}
        _, one = self.solve("thermal", meshes.thermal(nodes, elements, held, sources=1e3), "--direct")
        shift = len(nodes)
        both = meshes.thermal(nodes + [(x + 5, y) for x, y in nodes],
                              elements + [[n + shift for n in e] for e in elements],
                              held | {i + shift: 0.0 for i in held}, sources=1e3)
        _, two = self.solve("thermal", both, "--direct")
        self.assertEqual(two["factor_bytes"], one["factor_bytes"])


class Threads(Common):
    def test_thread_settings_do_not_change_the_direct_method(self):
        for dim, (cells, sides) in MESHES.items():
            solver = MECHANICAL[dim]
            with self.subTest(solver=solver):
                text = meshes.cantilever(cells, sides)
                alone = meshes.run(solver, text, "--direct")
                asked = meshes.run(solver, text, "--direct", env={
                    "CATORY_THREADS": "4", "CATORY_PARALLEL_MIN": "0", "CATORY_TIMING": "1"})
                self.assertEqual((asked.returncode, asked.stdout), (0, alone.stdout), asked.stderr)
                self.assertIn("timing tasks=1 ", asked.stderr)
                bad = meshes.run(solver, text, "--direct", env={"CATORY_THREADS": "0"})
                self.assertEqual((bad.returncode, bad.stdout), (2, ""), bad.stderr)
                self.assertIn("CATORY_THREADS", bad.stderr)


class Refusals(Common):
    def test_unsupported_models(self):
        nodes, elements = meshes.box((2, 2), (1.0, 1.0))
        self.refused("plane", meshes.mechanical(nodes, elements, {(0, 0): 0.0}, {}), 2,
                     "mechanism", "--direct")
        nodes3, elements3 = meshes.box((1, 1, 1), (1.0, 1.0, 1.0))
        self.refused("solid", meshes.mechanical(nodes3, elements3, {(0, 0): 0.0}, {}), 2,
                     "mechanism", "--direct")
        self.refused("thermal", meshes.thermal(nodes, elements, {}, sources=1.0), 2,
                     "no temperature reference", "--direct")

    def test_memory_limit(self):
        text = meshes.cantilever((20, 10, 10), (2.0, 1.0, 1.0))
        self.refused("solid", text, 1, "above the limit of 1048576", "--direct=1")
        _, info = self.solve("solid", text, "--direct=64")
        self.assertTrue(1 << 20 < info["factor_bytes"] <= 64 << 20)

    def test_arguments(self):
        text = meshes.heated((1, 1), (1.0, 1.0))
        for flags in (("--direct=0",), ("--direct=",), ("--direct=-1",), ("--direct=1048577",),
                      ("--direct=18446744073709551616",), ("--sparse",), ("--direct", "--direct")):
            for solver in meshes.BINARIES:
                with self.subTest(solver=solver, flags=flags):
                    self.refused(solver, text, 2, "usage:", *flags)


if __name__ == "__main__":
    unittest.main()
