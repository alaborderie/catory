"""Offline tests using manufactured rows only."""

import itertools
import unittest

if __package__:
    from . import harness, reference
else:
    import harness
    import reference


def records(source, kind):
    return [line.split()[1:] for line in source.splitlines() if line.startswith(kind+" ")]


class ModelTests(unittest.TestCase):
    def test_matrix(self):
        for flip, full, order, solver in itertools.product(
                (False, True), (True, False), ("forward", "reversed"), ("dense", "sparse")):
            with self.subTest(flip=flip, full=full, order=order, solver=solver):
                source = harness.build_model_text(flip, full, order, solver)
                self.assertEqual(records(source, "solver"),
                                 [["sparse_elastic_direct"]] if solver == "sparse" else [])
                nodes = records(source, "node")
                self.assertEqual(len(nodes), 21)
                for n, (idx, x, y) in enumerate(nodes):
                    self.assertEqual((int(idx), float(x), float(y)),
                                     (n, (n%3)*400/1000, (n//3)*25/1000))
                elements = records(source, "element")
                self.assertEqual([int(el[0]) for el in elements], list(range(24)))
                triangles = [tuple(map(int, el[1:])) for el in elements]
                self.assertEqual(triangles[0 if order == "forward" else -1],
                                 (0, 1, 3 if flip else 4))
                segments = records(source, "segment")
                self.assertEqual(len(segments), 2)
                for s, seg in enumerate(segments):
                    incident = [t for t in triangles if {9+s, 10+s}.issubset(t)]
                    self.assertEqual(len(incident), 2)
                    tri = tuple(map(int, seg[:3]))
                    self.assertEqual(tri, incident[0])
                    self.assertEqual({n//3 for n in tri},
                                     {2, 3} if order == "forward" else {3, 4})
                    self.assertEqual(seg[3:], [v for n in (*tri, 9+s, 10+s)
                                               for v in nodes[n][1:]])
                self.assertEqual(records(source, "drive"),
                                 [[str(n), "x"] for n in range(2 if full else 14, 21, 3)])
                self.assertEqual(records(source, "fix"),
                                 [[str(n), "x"] for n in range(0, 21, 3)] + [["0", "y"]])

    def test_refusals(self):
        for solver in ("dense", "sparse"):
            cases = harness.build_refusal_cases(solver)
            gap = records(cases["omission_gap"], "segment")
            self.assertEqual(len(gap), 1)
            self.assertEqual(gap[0][-4:], ["0", "0.075", "0.4", "0.075"])
            double = records(cases["double_count_shared_edge"], "segment")
            self.assertEqual(len(double), 3)
            self.assertEqual(double[0][-4:], double[1][-4:])
            self.assertNotEqual(double[0][:3], double[1][:3])
            self.assertNotEqual(double[1][-4:], double[2][-4:])
            bad = cases["undeclared_owner"]
            tri = records(bad, "segment")[0][:3]
            self.assertEqual(tri, ["9", "10", "12"])
            self.assertNotIn(set(tri), [set(el[1:]) for el in records(bad, "element")])


def manufactured(ref, full, solver):
    lines = ["# solver sparse_elastic_direct: synthetic"] if solver == "sparse" else []

    def emit(*values):
        lines.append(" ".join(map(str, values)))

    u = list(map(float, ref["u"]))
    f = list(map(float, ref["f"]))
    energy = float(ref["energy_total"])
    reaction = float(ref["R"])
    strains = [float(v)*1e-6/0.4 for v in ref["bar_um"]]
    steel_energy = sum(0.5*210e9*eps**2*0.0003*0.4 for eps in strains)
    concrete_energy = energy-steel_energy
    for n in range(24):
        emit("concrete", 0, n, 0.005, 0.1, 0.00049, *([0]*11), concrete_energy/24)
    for s, eps in enumerate(strains):
        stress = eps*210e9
        density = 0.5*stress*eps
        emit("steel", 0, s, 0.4, eps, stress, 500e6, 0, 0, 210e9, 0, 0,
             density, "elastic", stress*0.0003, density*0.0003*0.4, 0)
    for n in range(21):
        pair = f[2*n:2*n+2]
        emit("node", 0, n, *u[2*n:2*n+2], *pair, 0, 0, *pair)
    emit("global", 0, 4e-5, 27 if full else 31, 1, 0, 0, 0, 0, reaction/4e-5,
         concrete_energy, steel_energy, energy, *([0]*6), -reaction, reaction, 0, 0,
         0.01176, 0.00024)
    return "\n".join(lines)+"\n"


def mutate(source, prefix, index, value):
    lines = source.splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith(prefix+" "))
    fields = lines[i].split()
    fields[index] = str(value)
    lines[i] = " ".join(fields)
    return "\n".join(lines)+"\n"


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = reference.solve_case(1, False, False)
        cls.source = manufactured(cls.ref, False, "dense")

    def test_valid(self):
        for flip, full, solver in itertools.product((False, True), (False, True),
                                                    ("dense", "sparse")):
            with self.subTest(flip=flip, full=full, solver=solver):
                ref = reference.solve_case(1, flip, full)
                harness.audit_run(manufactured(ref, full, solver), flip, full, solver, ref)

    def reject(self, source, solver="dense", ref=None):
        with self.assertRaises(harness.AuditDisagreementError):
            harness.audit_run(source, False, False, solver, self.ref if ref is None else ref)

    def test_discrimination(self):
        other = reference.solve_case(1, True, False)
        with self.assertRaises(harness.AuditDisagreementError):
            harness.audit_run(self.source, True, False, "dense", other)
        for count in (0, 2):
            witness = reference.solve_case(count, False, False)
            self.reject(self.source, ref=witness)
            self.reject(manufactured(witness, False, "dense"))
        for key in ("right_N", "bar_um"):
            values = list(self.ref[key])
            values[0] += 1
            self.reject(self.source, ref={**self.ref, key: values})

    def test_corruption(self):
        for prefix, index, value in (
                ("node 0 0", 4, 1e-12), ("node 0 14", 3, 0),
                ("node 0 1", -1, 1), ("node 0 10", 3, 0),
                ("node 0 14", -2, 0), ("global 0", 12, 1),
                ("global 0", 13, 1), ("steel 0 0", 4, 0),
                ("steel 0 1", 13, "plastic"), ("steel 0 1", -1, 1),
                ("concrete 0 0", 3, "nan"), ("node 0 0", 2, 21)):
            with self.subTest(prefix=prefix, index=index):
                self.reject(mutate(self.source, prefix, index, value))
        self.reject(self.source, "sparse")
        self.reject("# solver sparse_elastic_direct: false\n"+self.source)

    def test_row_shape(self):
        for kind in ("concrete", "node", "steel", "global"):
            line = next(s for s in self.source.splitlines() if s.startswith(kind+" "))
            self.reject(self.source.replace(line+"\n", ""))
            self.reject(self.source+line+"\n")
            self.reject(self.source.replace(line, line+" 0"))
        self.reject(self.source+"unknown 0 0\n")


if __name__ == "__main__":
    unittest.main()
