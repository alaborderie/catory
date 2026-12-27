"""Tests of the bending oracle itself: it must accept the real solver and reject
wrong solutions. Needs build/plane.

    python3 -m unittest discover -s validation -v
"""

import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bending as b

BINARY = b.ROOT / "build" / "plane"


def solve(ny):
    import subprocess
    import tempfile
    from pathlib import Path

    mesh = b.Mesh(ny)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "model.txt"
        with open(model, "w") as f:
            b.write_model(mesh, f)
        done = subprocess.run([str(BINARY), str(model)], capture_output=True, text=True, check=True)
    u, reaction, stress, solver = b.read_output(io.StringIO(done.stdout))
    dofs = 2 * len(mesh.nodes)
    assert (solver["dofs_total"], solver["dofs_free"]) == (dofs, dofs - 3), solver
    return mesh, u, reaction, stress


def study(solutions):
    levels = [{"ny": m.ny, "h_m": m.h, **b.evaluate(m, u, r, s)} for m, u, r, s in solutions]
    b.add_orders(levels)
    return levels


class ExactProblem(unittest.TestCase):
    def test_exact_field_satisfies_law_and_equilibrium(self):
        """Central differences are exact on quadratics, up to rounding."""
        d = 1e-3
        for x, y in ((0.3, -0.4), (1.7, 0.45)):
            ux = [(p - m) / (2 * d) for p, m in zip(b.exact_u(x + d, y), b.exact_u(x - d, y))]
            uy = [(p - m) / (2 * d) for p, m in zip(b.exact_u(x, y + d), b.exact_u(x, y - d))]
            exx, eyy, gxy = ux[0], uy[1], uy[0] + ux[1]
            c = b.YOUNG / (1 - b.POISSON ** 2)
            got = (c * (exx + b.POISSON * eyy), c * (eyy + b.POISSON * exx),
                   b.YOUNG / (2 * (1 + b.POISSON)) * gxy)
            for value, want in zip(got, b.exact_stress(x, y)):
                self.assertAlmostEqual(value / b.SIGMA_MAX, want / b.SIGMA_MAX, delta=1e-9)
            # sigma_xx does not depend on x, the other components vanish.
            self.assertEqual(b.exact_stress(x + d, y), b.exact_stress(x, y))

    def test_quadrature_is_exact_to_degree_four(self):
        """Over the reference triangle, int x^i y^j = i! j! / (i + j + 2)!."""
        for i in range(5):
            for j in range(5 - i):
                got = sum(w * 0.5 * l2 ** i * l3 ** j for (_, l2, l3), w in b.QUADRATURE)
                want = math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2)
                self.assertAlmostEqual(got, want, delta=1e-14, msg=f"x^{i} y^{j}")

    def test_loads_have_no_resultant_and_the_exact_moment(self):
        for ny in (2, 8, 20):
            mesh = b.Mesh(ny)
            forces = b.loads(mesh)
            right = {n: f for (n, _), f in forces.items() if mesh.nodes[n][0] == b.LENGTH}
            self.assertAlmostEqual(math.fsum(forces.values()), 0.0, delta=1e-7)
            self.assertAlmostEqual(math.fsum(right.values()), 0.0, delta=1e-7)
            moment = math.fsum(mesh.nodes[n][1] * f for n, f in right.items())
            self.assertAlmostEqual(moment / b.MOMENT, 1.0, delta=1e-13)

    def test_million_dof_mesh_is_reachable(self):
        self.assertEqual(b.counts(512)["dofs"], 1_051_650)
        with self.assertRaises(ValueError):
            b.counts(7)

    def test_error_norm_of_a_known_perturbation(self):
        """Zero displacement and stress must give relative errors of one."""
        mesh = b.Mesh(4)
        zero = [0.0] * (2 * len(mesh.nodes))
        got = b.evaluate(mesh, zero, zero, [(0.0, 0.0, 0.0)] * len(mesh.elements))
        self.assertAlmostEqual(got["l2_u_relative"], 1.0, delta=1e-14)
        self.assertAlmostEqual(got["l2_stress_relative"], 1.0, delta=1e-14)
        # ||sigma||^2 = L * int (E K y)^2 dy
        want = math.sqrt(b.LENGTH * (b.YOUNG * b.K) ** 2 * b.HEIGHT ** 3 / 12)
        self.assertAlmostEqual(got["l2_stress_Pa_m"] / want, 1.0, delta=1e-13)


class Provenance(unittest.TestCase):
    def test_hash_covers_the_workspace_the_engine_and_the_solver(self):
        files = b.source_files()
        for name in ("workspace.blood", "fem/package.blood", "fem/solve.blood",
                     "plane/src/main.blood", "plane/src/package.blood"):
            self.assertIn(name, files)

    def test_recorded_results_belong_to_the_current_sources(self):
        def reject(token):
            raise ValueError(f"not strict JSON: {token}")

        report = json.loads((b.ROOT / "validation" / "results.json").read_text(),
                            parse_constant=reject)
        self.assertEqual(report["environment"]["solver_sources_sha256"], b.sources_sha256())
        self.assertTrue(report["passed"])


class Environment(unittest.TestCase):
    def test_requested_threads_are_separate_and_absence_is_explicit(self):
        self.assertEqual(b.requested_thread_environment({}),
                         {"CATORY_THREADS": None, "BLOOD_THREADS": None})
        for name in ("CATORY_THREADS", "BLOOD_THREADS"):
            other = "BLOOD_THREADS" if name == "CATORY_THREADS" else "CATORY_THREADS"
            for value in (1, 4):
                with self.subTest(name=name, value=value):
                    self.assertEqual(b.requested_thread_environment({name: str(value)}),
                                     {name: value, other: None})

    def test_explicit_plus_and_leading_zeroes(self):
        for text, expected in (("+1", 1), ("00000000001", 1), ("+00004", 4),
                               ("0" * 5000 + "4096", 4096), ("+00000", "invalid"),
                               ("++1", "invalid"), ("+4097", "invalid")):
            with self.subTest(text=text):
                got = b.requested_thread_environment({"CATORY_THREADS": text})
                self.assertEqual(got["CATORY_THREADS"], expected)

    def test_invalid_and_arbitrary_values_are_not_exported(self):
        for bad in ("", "0", "4097", "-1", "four", "1.0", " 4", "4 ",
                    "/home/someone/private", "secret-token"):
            with self.subTest(bad=bad):
                got = b.requested_thread_environment({"CATORY_THREADS": bad,
                                                      "BLOOD_THREADS": bad})
                self.assertEqual(got, {"CATORY_THREADS": "invalid",
                                       "BLOOD_THREADS": "invalid"})
                if bad:
                    self.assertNotIn(bad, json.dumps(got))
        got = b.requested_thread_environment({
            "CATORY_THREADS": "4", "BLOOD_THREADS": "1",
            "CATORY_TOKEN": "secret", "BLOOD_CC": "/private/clang",
            "HOME": "/private/home", "PATH": "/private/bin"})
        self.assertEqual(got, {"CATORY_THREADS": 4, "BLOOD_THREADS": 1})

    def test_environment_records_the_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / "plane"
            binary.write_bytes(b"binary")
            with mock.patch.dict(os.environ, {"CATORY_THREADS": "4", "BLOOD_THREADS": "1",
                                              "BLOOD_CC": "/private/clang"}, clear=True), \
                    mock.patch.object(b, "first_line", return_value="test"):
                report = b.environment(binary)
        self.assertEqual(report["requested_thread_environment"],
                         {"CATORY_THREADS": 4, "BLOOD_THREADS": 1})
        self.assertNotIn("private", json.dumps(report))


class Oracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # ny = 8 to 32 is still pre-asymptotic (order 1.79 in u).
        cls.good = [solve(ny) for ny in (16, 32, 64)]

    def failures(self, change):
        return "\n".join(b.verdict(study([change(*solution) for solution in self.good])))

    def test_accepts_the_solver(self):
        self.assertEqual(b.verdict(study(self.good)), [])

    def test_rejects_one_moved_node(self):
        def change(mesh, u, r, s):
            u = list(u)
            u[2 * mesh.node(mesh.nx // 2, mesh.ny // 2) + 1] *= 1.001
            return mesh, u, r, s
        self.assertIn("true_relative_residual", self.failures(change))

    def test_rejects_the_nodal_interpolant_of_the_exact_field(self):
        """Accurate, but not the solution of the discrete system."""
        def change(mesh, u, r, s):
            return mesh, [v for p in mesh.nodes for v in b.exact_u(*p)], r, s
        self.assertIn("true_relative_residual", self.failures(change))

    def test_rejects_scaled_displacements(self):
        def change(mesh, u, r, s):
            return mesh, [1.01 * v for v in u], r, s
        text = self.failures(change)
        self.assertIn("true_relative_residual", text)
        self.assertIn("strain energy above", text)

    def test_rejects_stresses_that_do_not_match_the_displacements(self):
        def change(mesh, u, r, s):
            return mesh, u, r, [(1.001 * a, c, d) for a, c, d in s]
        self.assertIn("stress_vs_displacement", self.failures(change))

    def test_rejects_wrong_reactions(self):
        def change(mesh, u, r, s):
            r = list(r)
            node, axis = next(iter(b.supports(mesh)))
            r[2 * node + axis] += 1.0
            return mesh, u, r, s
        self.assertIn("reported_reaction_gap", self.failures(change))

    def test_rejects_a_shift_that_violates_the_supports(self):
        """A rigid translation: no residual, no stress, and the projection hides it."""
        def change(mesh, u, r, s):
            u = list(u)
            u[0::2] = [v + 0.001 * mesh.h ** 2 for v in u[0::2]]
            return mesh, u, r, s
        self.assertIn("prescribed_u_error_max_m", self.failures(change))

    def test_rejects_non_finite_solutions(self):
        mesh, u, r, s = self.good[0]
        top = 2 * mesh.node(0, mesh.ny)  # horizontal reaction of the upper support
        for bad in (math.nan, math.inf, -math.inf):
            for name, index in (("u", 0), ("reaction", top), ("stress", 0)):
                arrays = {"u": list(u), "reaction": list(r), "stress": list(s)}
                arrays[name][index] = (bad, 0.0, 0.0) if name == "stress" else bad
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, "non-finite"):
                    b.evaluate(mesh, *arrays.values())

    def test_rejects_non_finite_printed_numbers(self):
        lines = ("# solver cg jacobi iterations 1 relative_residual {}",
                 "# equilibrium sum_fx_N 0 sum_fy_N {} sum_mz_Nm 0",
                 "node 1 {} 0 0 0 0 0", "node 1 0 0 0 0 {} 0",
                 "element 1 {} 0 0 0", "element 1 0 0 0 {}")
        for line in lines:
            for bad in ("nan", "inf", "-inf"):
                with self.subTest(line=line, bad=bad), self.assertRaisesRegex(ValueError, "non-finite"):
                    b.read_output([line.format(bad)])

    def test_rejects_ids_that_are_not_the_sequence_one_to_n(self):
        rows = {"node": "node {} 0 0 0 0 0 0", "element": "element {} 0 0 0 0"}
        for kind, row in rows.items():
            u, _, stress, _ = b.read_output([row.format(1), row.format(2)])
            self.assertEqual(len(u) // 2 + len(stress), 2)
            for ids in (("1", "1"), ("0",), ("2",), ("1", "3"), ("2", "1"), ("-1",),
                        ("1.0",), ("1.5",), ("1e0",), ("01",), ("x",), ("nan",), ("inf",)):
                with self.subTest(kind=kind, ids=ids), self.assertRaisesRegex(ValueError, " id "):
                    b.read_output([row.format(i) for i in ids])

    def test_rejects_malformed_lines(self):
        for line in ("", "   ", "#", "node", "node 1 0 0 0 0 0", "node 1 0 0 0 0 0 0 0",
                     "element 1 0 0 0", "element 1 0 0 0 0 0", "nodes 1 0 0 0 0 0 0",
                     "error: no convergence", "# unknown", "# dofs total 54",
                     "# dofs total 54.0 free 48", "# equilibrium sum_fx_N 0"):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "malformed"):
                b.read_output([line])

    def test_rejects_values_that_are_not_numbers(self):
        for line in ("node 1 0 0 abc 0 0 0", "element 1 0 0 0 abc"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                b.read_output([line])

    def test_rejects_non_finite_metrics(self):
        levels = study(self.good)
        levels[0]["reaction_max_over_half_edge_force"] = math.nan
        levels[1]["l2_u_m2"] = math.inf
        text = "\n".join(b.verdict(levels))
        self.assertIn("reaction_max_over_half_edge_force is not finite", text)
        self.assertIn("l2_u_m2 is not finite", text)

    def test_rejects_errors_that_do_not_converge(self):
        levels = study(self.good)
        for name in ("order_u", "order_u_strain_part", "order_stress"):
            levels[-1][name] = 0.0
        text = "\n".join(b.verdict(levels))
        for name in ("order_u =", "order_u_strain_part", "order_stress"):
            self.assertIn(name, text)

    def test_rigid_motion_is_removed_from_the_strain_part(self):
        mesh, u, r, s = self.good[0]
        moved = list(u)
        for n, (x, y) in enumerate(mesh.nodes):
            moved[2 * n] += 1e-4 - 3e-4 * y
            moved[2 * n + 1] += -2e-4 + 3e-4 * x
        before = b.evaluate(mesh, u, r, s)
        after = b.evaluate(mesh, moved, r, s)
        self.assertGreater(after["l2_u_m2"], 10 * before["l2_u_m2"])
        self.assertAlmostEqual(after["l2_u_strain_part_m2"] / before["l2_u_strain_part_m2"], 1.0,
                               delta=1e-6)


if __name__ == "__main__":
    unittest.main()
