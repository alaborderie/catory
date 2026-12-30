"""Synthetic histories only. No executable or external packages required."""

from fractions import Fraction
import math
import unittest

if __package__:
    from . import witness as w
else:
    import witness as w


def scalar_history(meta):
    # h=1/2. The center belongs to 24 tetrahedra, V=1/48 each.
    # Mii=24*2*V/20=1/20. Six axial neighbors contribute h each to Kii.
    center = 13
    dt = Fraction(1, 200)
    mass_dt = Fraction(1, 20)/dt
    stiffness = 3
    lines = ["# catory thermal: dimension 3 nodes 27 elements 48 parts 1",
             "# dofs total 27 free 1",
             "# transient scheme backward_euler dt 0.005 steps 8"]
    rise = Fraction(100)
    for step in range(1, 9):
        old = rise
        rise = mass_dt*old/(mass_dt+stiffness)
        change = rise-old
        storage = change/(8*dt)
        lines.extend([f"# step {step} time_s {step*0.005}",
                      "# solver cg jacobi iterations 1 relative_residual 0",
                      f"# energy source_W 0 boundary_flux_W 0 reaction_W {float(storage)} "
                      f"storage_W {float(storage)} imbalance_W 0",
                      "# node id x_m y_m z_m T reaction_W"])
        for i, p in enumerate(meta["nodes"]):
            if i == center:
                temp, reaction = float(300+rise), 0
            else:
                temp = 300
                shared = sum(center in e and i in e for e in meta["elements"])
                reaction = shared*change/(48*20*dt)
                if abs(i-center) in (1, 3, 9):
                    reaction -= rise/2
            lines.append(f"node {i+1} {p[0]} {p[1]} {p[2]} {temp} {float(reaction)}")
        lines.append("# element id qx_W_m2 qy_W_m2 qz_W_m2")
        for idx, e in enumerate(meta["elements"], 1):
            # The center shape function is one at the center and zero on
            # the opposite face. Infer its normal from the other vertices.
            q = [0.0]*3
            if center in e:
                others = [meta["nodes"][i] for i in e if i != center]
                u, v, z = (tuple(int(2*x-1) for x in p) for p in others)
                a = [x-y for x, y in zip(v, u)]
                b = [x-y for x, y in zip(z, u)]
                normal = [a[j]*b[k]-a[k]*b[j] for j, k in ((1, 2), (2, 0), (0, 1))]
                dot = sum(x*y for x, y in zip(normal, u))
                q = [float(2*rise*x/dot) for x in normal]
            lines.append(f"element {idx} {q[0]} {q[1]} {q[2]}")
    return "\n".join(lines)+"\n"


def parse(text):
    return w.parse_transient_output(text, 27, 48, 8, 0.005)


def change_field(text, prefix, index, value):
    lines = text.splitlines()
    pos = next(i for i, line in enumerate(lines) if line.startswith(prefix))
    fields = lines[pos].split()
    fields[index] = str(value(float(fields[index])) if callable(value) else value)
    lines[pos] = " ".join(fields)
    return "\n".join(lines)+"\n"


class WitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.meta = w.generate_cube_model(2)
        cls.output = scalar_history(cls.meta)

    def test_cube(self):
        text, meta = w.generate_cube_model(4, L=2.0)
        nodes = meta["nodes"]
        self.assertEqual(len(nodes), 125)
        self.assertEqual(len(meta["elements"]), 384)
        self.assertEqual(text.count("\nnode "), 125)
        self.assertEqual(text.count("\nelement "), 384)
        self.assertEqual(text.count("\ninitial_temperature "), 125)
        self.assertEqual(len(meta["fixed"]), 125-27)
        used = {i for e in meta["elements"] if any(j not in meta["fixed"] for j in e)
                for i in e}
        self.assertEqual(used, {i for i, p in enumerate(nodes) if not (0 in p and 2 in p)})
        self.assertEqual(len(used), 125-6*4)
        volumes = []
        for e in meta["elements"]:
            p, q, r, s = (nodes[i] for i in e)
            a, b, c = ([x-y for x, y in zip(v, p)] for v in (q, r, s))
            det = sum(a[i]*(b[j]*c[k]-b[k]*c[j]) for i, j, k in
                      ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
            self.assertGreater(abs(det), 0)
            volumes.append(abs(det)/6)
        self.assertAlmostEqual(math.fsum(volumes), 8)
        for i, p in enumerate(nodes):
            if any(x in (0, 2) for x in p):
                self.assertEqual(meta["fixed"][i], 300)
                self.assertEqual(meta["initial"][i], 300)
        self.assertEqual(meta["initial"][nodes.index((1, 1, 1))], 400)

    def test_modes(self):
        p = (0.25, 0.5, 0.5)
        modes = ((1, 1, 1, 100), (2, 1, 1, 40))
        _, meta = w.generate_cube_model(4, modes=modes)
        self.assertAlmostEqual(meta["initial"][meta["nodes"].index(p)], 340+50*math.sqrt(2))
        rate = 3*math.pi**2
        self.assertAlmostEqual(w.exact_temperature(*p, 0.04, modes=modes),
            300+50*math.sqrt(2)*math.exp(-rate*0.04)+40*math.exp(-2*rate*0.04))
        self.assertAlmostEqual(w.semidiscrete_be_temperature(*p, 8, 0.005, modes=modes),
            300+50*math.sqrt(2)/(1+rate*0.005)**8+40/(1+rate*0.01)**8)

    def test_scalar_history(self):
        parsed = parse(self.output)
        metrics = w.verify_transient_result(parsed, self.meta, parse(self.output))
        for key in ("true_residual_rel", "max_flux_err", "max_energy_err"):
            self.assertLess(metrics[key], 1e-13)
        self.assertEqual(metrics["steps_matched"], 8)
        self.assertEqual(metrics["max_abs_T_diff_K"], 0)
        for step in metrics["steps"]:
            for errors in (step, step["spatial"]):
                for key in ("max_abs_err_K", "l2_err_K", "rel_l2_err"):
                    self.assertTrue(0 < errors[key] < math.inf)

    def test_mt_gap_in_first_step(self):
        changed = change_field(self.output, "node 14 ", 5, lambda x: x+2e-10)
        with self.assertRaisesRegex(w.VerificationError, "MT temperature gap"):
            w.verify_transient_result(parse(changed), self.meta, parse(self.output))

    def test_malformed(self):
        for bad in (self.output.split("# step 8 ")[0], self.output.replace("steps 8", "steps 7"),
                    self.output+"# step 9 time_s 0.045\n",
                    change_field(self.output, "node 14 ", 5, "nan"),
                    change_field(self.output, "node 14 ", 5, "inf"),
                    change_field(self.output, "node 1 ", 1, 2),
                    change_field(self.output, "element 2 ", 1, 1),
                    self.output.rsplit("element 48 ", 1)[0]):
            with self.assertRaises(w.VerificationError):
                parse(bad)

    def test_corruption(self):
        for prefix, field, reason in (("node 1 ", 5, "Dirichlet"),
                                      ("node 14 ", 5, "true residual"),
                                      ("# energy ", 9, "energy"),
                                      ("element 1 ", 2, "flux"),
                                      ("node 14 ", 6, "reaction"),
                                      ("node 1 ", 6, "reaction")):
            with self.subTest(prefix=prefix, field=field):
                changed = change_field(self.output, prefix, field, lambda x: x+1e-3)
                with self.assertRaisesRegex(w.VerificationError, reason):
                    w.verify_transient_result(parse(changed), self.meta)

    def test_timing_invariants(self):
        import profile_seq as ps
        ok = ("timing tasks=1 parse_ns=10 references_ns=2 assembly_ns=20 "
              "solve_ns=50 pcg_ns=30 post_ns=15 write_ns=18 total_ns=100\n")
        parsed = ps.timing(ok)
        self.assertEqual(parsed["tasks"], 1)
        self.assertEqual(parsed["references_ns"], 2)
        self.assertEqual(parsed["total_ns"], 100)
        for bad in (
            ok.replace("tasks=1", "tasks=2"),
            ok.replace("references_ns=2 ", ""),
            ok.replace("total_ns=100", "total_ns=101"),
            ok.replace("pcg_ns=30 post_ns=15", "pcg_ns=40 post_ns=15"),
        ):
            with self.assertRaises(ValueError):
                ps.timing(bad)


if __name__ == "__main__":
    unittest.main()
