"""Vérification statique des paquets et parcours CLI, Blood sur opt-in."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    Constraint, EditorModel, ElasticMaterial, NodalForce, Node, OutputError,
    ProvenanceError, Triangle, import_gmsh, provenance, run, solve,
)
from ui.editor.examples import cantilever_2d, traction_strip  # noqa: E402
from ui.editor.tests.test_solve import REAL_ENABLED, fake_result, plane_class  # noqa: E402


def witness(force, factor):
    # T3 unité, épaisseur 1, traction uniforme xx. La section équivalente
    # au nœud 2 vaut 1/2. Le bord vertical reprend la force au nœud 1.
    model = EditorModel(
        [Node(1, 0., 0.), Node(2, 1., 0.), Node(3, 0., 1.)],
        [Triangle(1, 1, 2, 3)], ElasticMaterial(210e9, 0.3), 1.,
        constraints=[Constraint(1, "x", 0.), Constraint(1, "y", 0.),
                     Constraint(3, "x", 0.)],
        forces=[NodalForce(2, "x", force)])
    load = force * factor
    stress = 2 * load
    strain = stress / model.material.E_Pa
    result = SimpleNamespace(
        iterations=1, residual=0.,
        displacement=[[0., 0.], [strain, 0.], [0., -0.3 * strain]],
        reaction=[[-load, 0.], [0., 0.], [0., 0.]],
        stress=[[stress, 0., 0.]], von_mises=[abs(stress)])
    return model, solve.format_result(model, result)


def unit_square(renumbered=False):
    if renumbered:
        # A → B : (2, 4, 1, 3). La cellule en cisaillement devient horaire.
        points = [(0., 1.), (0., 0.), (1., 1.), (1., 0.)]
        cells = [(2, 3, 1), (2, 3, 4)]
        bottom, top = 4, 3
    else:
        points = [(0., 0.), (1., 0.), (0., 1.), (1., 1.)]
        cells = [(1, 2, 4), (1, 4, 3)]
        bottom, top = 2, 4
    return EditorModel(
        [Node(i, *point) for i, point in enumerate(points, 1)],
        [Triangle(i, *cell) for i, cell in enumerate(cells, 1)],
        ElasticMaterial(200e9, 0.), 0.01,
        constraints=[Constraint(i, axis, 0.) for i, (x, _) in enumerate(points, 1)
                     for axis in ("xy" if x == 0. else "y")],
        forces=[NodalForce(bottom, "x", -500.), NodalForce(top, "x", 1500.)])


def square_result(factor, renumbered=False):
    displacement = [[0., 0.], [0., 0.], [0., 0.], [1e-6 * factor, 0.]]
    reaction = [[0., -500. * factor], [0., 500. * factor], [-1000. * factor, 0.], [0., 0.]]
    stress = [[0., 0., 1e5 * factor], [2e5 * factor, 0., 0.]]
    vm = [math.sqrt(3e10) * factor, 2e5 * factor]
    if renumbered:
        displacement = [displacement[i] for i in (2, 0, 3, 1)]
        reaction = [reaction[i] for i in (2, 0, 3, 1)]
        stress.reverse()
        vm.reverse()
    return SimpleNamespace(iterations=1, residual=0., displacement=displacement,
                           reaction=reaction, stress=stress, von_mises=vm)


def square_rows():
    for i, j, values in (
            (1, 2, (0., 0., 0., -500.)), (2, 4, (0., 0., 0., 500.)),
            (3, 1, (0., -1000., 0., 0.)), (4, 3, (1e-6, 0., 0., 0.))):
        for field, unit, value in zip(("ux", "rx", "uy", "ry"), ("m", "N", "m", "N"), values):
            yield "node", i, j, field, unit, value
    for i, j, values in ((1, 2, (0., 0., 1e5, math.sqrt(3e10))),
                         (2, 1, (2e5, 0., 0., 2e5))):
        for field, value in zip(("sxx", "syy", "sxy", "von_mises"), values):
            yield "cell", i, j, field, "Pa", value


def supported_strip():
    model = import_gmsh(traction_strip.MSH_PATH, unit="mm", E_Pa=210e9,
                        nu=0.3, thickness_m=0.01)
    model.fix_group("left", "x", 0.)
    model.fix_group("bottom_left", "y", 0.)
    return model


def analytical_strip(case):
    # FACTOR = 0.5, section 0.2 × 0.01 m², deux nœuds par bord vertical.
    if case == "traction":
        model = traction_strip.build_model()
        stress = 10.5e6
    elif case == "pressure":
        model = supported_strip()
        model.add_pressure("p", "right", 21e6)
        stress = -10.5e6
    elif case == "prescribed":
        model = supported_strip()
        model.fix_group("right", "x", 1e-4)
        stress = 10.5e6
    else:
        raise ValueError(case)
    strain = stress / 210e9
    share = stress * 0.001
    right = share if case == "prescribed" else 0.
    result = SimpleNamespace(
        iterations=1, residual=0.,
        displacement=[[strain * n.x_m, -0.3 * strain * n.y_m] for n in model.nodes],
        reaction=[[-share, 0.], [right, 0.], [-share, 0.], [right, 0.]],
        stress=[[stress, 0., 0.] for _ in model.triangles],
        von_mises=[abs(stress) for _ in model.triangles])
    return model, result


def reverse_sxx(result):
    for stress in result.stress:
        stress[0] = -stress[0]


class CliCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ma, self.mb = self.root / "ma.json", self.root / "mb.json"
        self.a, self.b = self.root / "a.json", self.root / "b.json"
        self.ra, self.rb = self.root / "a.txt", self.root / "b.txt"
        self.x, self.y = self.root / "x.txt", self.root / "y.txt"
        self.delta = self.root / "delta.csv"

    def cli(self, *args, code=0):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = run.main(list(map(str, args)))
        self.assertEqual(status, code, err.getvalue())
        self.assertEqual(out.getvalue(), "")
        if code:
            self.assertTrue(err.getvalue().startswith("erreur : "))
            self.assertNotIn("échec inattendu", err.getvalue())
        else:
            self.assertEqual(err.getvalue(), "")
        return err.getvalue()

    def pair(self, fa, fb):
        return ["verify-ab", "--model-a", self.ma, "--factor-a", fa,
                "--bundle-a", self.a, "--model-b", self.mb, "--factor-b", fb,
                "--bundle-b", self.b, "--result-a", self.ra, "--result-b", self.rb,
                "--extract-a", self.x, "--extract-b", self.y]

    def comparison(self, fa, fb, nodes, cells, *, check_mechanics=False):
        flags = ["--check-mechanics"] if check_mechanics else []
        self.cli(*self.pair(fa, fb), "--comparison", self.delta, *flags)
        raw = self.delta.read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertTrue(raw.endswith(b"\n"))
        self.assertEqual(raw.splitlines()[0],
                         b"entity,id,field,unit,factor_a,factor_b,a,b,delta_b_minus_a")
        rows = list(csv.DictReader(StringIO(raw.decode("ascii"))))
        expected = [("node", i, field, unit) for i in range(1, nodes + 1)
                    for field, unit in (("ux", "m"), ("rx", "N"), ("uy", "m"), ("ry", "N"))]
        expected.extend(("cell", i, field, "Pa") for i in range(1, cells + 1)
                        for field in ("sxx", "syy", "sxy", "von_mises"))
        self.assertEqual([(r["entity"], int(r["id"]), r["field"], r["unit"])
                          for r in rows], expected)
        values = {}
        for row in rows:
            self.assertNotIn("-0.0", row.values())
            self.assertEqual(float(row["factor_a"]), float(fa))
            self.assertEqual(float(row["factor_b"]), float(fb))
            a, b, delta = (float(row[key]) for key in ("a", "b", "delta_b_minus_a"))
            self.assertEqual(delta, b - a)
            values[int(row["id"]), row["field"]] = (a, b, delta)
        self.assertEqual(self.x.read_bytes(), self.ra.read_bytes())
        self.assertEqual(self.y.read_bytes(), self.rb.read_bytes())
        return values

    def write_square_input(self, role, model, result):
        if role == "A":
            path, raw, bundle, factor = self.ma, self.ra, self.a, "1"
        else:
            path, raw, bundle, factor = self.mb, self.rb, self.b, "0.5"
        model.save(path)
        text = solve.format_result(model, result)
        raw.write_bytes(text.encode("ascii"))
        bundle.write_bytes(provenance.build_bundle_bytes(
            model, factor, float(factor), role, text))

    def refuse_square(self, *, exact=True, target=None):
        args = self.pair("1", "0.5")
        self.cli(*args[:args.index("--extract-a")])
        outputs = (self.x, self.y, self.delta)
        for path in outputs:
            path.write_bytes(path.name.encode("ascii"))
        before = {path: path.read_bytes() for path in outputs}
        if target is not None and target != solve.LOCK_PATH:
            before[target] = target.read_bytes()
        if target is None:
            with self.assertRaises(ProvenanceError):
                provenance.verify_ab(
                    self.ma, "1", self.a, self.mb, "0.5", self.b,
                    result_a_path=self.ra, result_b_path=self.rb,
                    extract_a_path=self.x, extract_b_path=self.y,
                    comparison_path=self.delta, match_exact=exact)
        self.cli(*args, "--comparison", target or self.delta,
                 *(["--match-exact"] if exact else []), code=1)
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data)

    def check_square(self, *, real=False):
        self.refuse_square(exact=False)
        self.cli(*self.pair("1", "0.5"), "--comparison", self.delta, "--match-exact")
        self.assertEqual(self.x.read_bytes(), self.ra.read_bytes())
        self.assertEqual(self.y.read_bytes(), self.rb.read_bytes())
        raw = self.delta.read_bytes()
        self.assertTrue(raw.startswith(
            b"entity,id_a,id_b,field,unit,factor_a,factor_b,a,b,delta_b_minus_a\n"))
        rows = list(csv.reader(StringIO(raw.decode("ascii"))))[1:]
        self.assertEqual(len(rows), 24)
        for row, (entity, i, j, field, unit, a) in zip(rows, square_rows()):
            with self.subTest(entity=entity, node_or_cell=i, field=field):
                self.assertEqual(row[:7], [entity, str(i), str(j), field, unit, "1.0", "0.5"])
                left, right, delta = map(float, row[7:])
                self.assertEqual(delta, right - left)
                expected = (a, a / 2, -a / 2)
                if real:
                    tolerance = {"m": 1e-13, "N": 1e-4, "Pa": 0.01}[unit]
                    for value, reference in zip((left, right, delta), expected):
                        self.assertAlmostEqual(value, reference, delta=tolerance)
                else:
                    self.assertEqual((left, right, delta), expected)

    def refuse_square_mutants(self):
        result = provenance.parse_result_v1(self.rb.read_text("ascii"), unit_square(True))
        for change in ("otherDiagonal", "ulp"):
            with self.subTest(change=change):
                model = unit_square(True)
                if change == "otherDiagonal":
                    # (2,4,3) et (1,2,3) dans la numérotation de A.
                    model.triangles = [Triangle(1, 4, 3, 1), Triangle(2, 2, 1, 4)]
                else:
                    model.nodes[3] = Node(4, math.nextafter(1., 2.), 0.)
                self.write_square_input("B", model, result)
                self.refuse_square()

    def workflow(self, first, second, fa, fb):
        first.save(self.ma)
        second.save(self.mb)
        self.cli("solve", self.ma, fa, self.ra, "--bundle", self.a, "--role", "A")
        self.cli("solve", self.mb, fb, self.rb, "--role", "B", "--bundle", self.b)
        self.cli("verify-bundle", "--model", self.ma, "--factor", fa,
                 "--bundle", self.a, "--role", "A", "--result", self.ra,
                 "--extract", self.x)
        self.assertEqual(self.x.read_bytes(), self.ra.read_bytes())
        self.x.write_bytes(b"ancien")
        args = self.pair(fa, fb)
        self.cli(*args)
        self.assertEqual(self.x.read_bytes(), self.ra.read_bytes())
        self.assertEqual(self.y.read_bytes(), self.rb.read_bytes())
        ia, ib = args.index(self.a), args.index(self.b)
        args[ia], args[ib] = args[ib], args[ia]
        self.assertIn("rôle", self.cli(*args, code=1))


class ProvenanceTests(CliCase):
    def setUp(self):
        super().setUp()
        lock = patch.object(solve, "LOCK_PATH", self.root / "lock")
        lock.start()
        self.addCleanup(lock.stop)
        self.model, self.text = witness(1000., 2.)
        other, self.other_text = witness(2000., 1.)
        self.model.save(self.ma)
        other.save(self.mb)
        self.ra.write_bytes(self.text.encode("ascii"))
        self.rb.write_bytes(self.other_text.encode("ascii"))
        self.a.write_bytes(provenance.build_bundle_bytes(
            self.model, "2", 2., "A", self.text))
        self.b.write_bytes(provenance.build_bundle_bytes(
            other, "1", 1., "B", self.other_text))
        self.args = (self.ma, "2", self.a, self.mb, "1", self.b)

    def write_b(self, model, text):
        model.save(self.mb)
        self.b.write_bytes(provenance.build_bundle_bytes(model, "1", 1., "B", text))
        self.rb.write_bytes(text.encode("ascii"))

    def test_match_exact_square(self):
        self.write_square_input("A", unit_square(), square_result(1.))
        self.write_square_input("B", unit_square(True), square_result(0.5, True))
        self.check_square()

        self.write_square_input("B", unit_square(), square_result(0.5))
        self.cli(*self.pair("1", "0.5"), "--comparison", self.delta)
        expected = ["entity,id,field,unit,factor_a,factor_b,a,b,delta_b_minus_a\n"]
        for entity, i, _, field, unit, a in square_rows():
            b = a / 2
            expected.append(f"{entity},{i},{field},{unit},1.0,0.5,{a},{b},{b - a}\n")
        self.assertEqual(self.delta.read_bytes(), "".join(expected).encode("ascii"))

    def test_match_exact_refusals_and_usage(self):
        self.write_square_input("A", unit_square(), square_result(1.))
        self.write_square_input("B", unit_square(True), square_result(0.5, True))
        args = self.pair("1", "0.5")
        self.cli(*args, "--match-exact", code=2)
        self.cli(*args, "--comparison", self.delta, "--match-exact", "--match-exact", code=2)
        inputs = (self.ma, "1", self.a, self.mb, "0.5", self.b)
        with self.assertRaises(solve.InputError):
            provenance.verify_ab(*inputs, match_exact=True)
        with self.assertRaises(solve.InputError):
            provenance.verify_ab(*inputs, comparison_path=self.delta, match_exact=1)
        for target in (self.ma, self.mb, self.a, self.b, self.ra, self.rb,
                       self.x, self.y, solve.LOCK_PATH):
            with self.subTest(target=target):
                self.refuse_square(target=target)
        self.refuse_square_mutants()

        left, right = square_result(1.), square_result(0.5, True)
        left.reaction[0][0], right.reaction[1][0] = -1e308, 1e308
        self.write_square_input("A", unit_square(), left)
        self.write_square_input("B", unit_square(True), right)
        self.refuse_square()

    def test_match_exact_ambiguous_and_different_counts(self):
        def disconnected(x):
            return EditorModel(
                [Node(1, 0., 0.), Node(2, 1., 0.), Node(3, 0., 1.),
                 Node(4, x, 0.), Node(5, -1., 0.), Node(6, 0., -1.)],
                [Triangle(1, 1, 2, 3), Triangle(2, 4, 5, 6)],
                ElasticMaterial(200e9, 0.), 0.01,
                constraints=[Constraint(i, axis, 0.) for i in (1, 3, 4, 6) for axis in "xy"],
                forces=[NodalForce(2, "x", 1.), NodalForce(5, "x", -1.)])

        def fan(count):
            model = unit_square()
            model.nodes.append(Node(5, 0.5, 0.5))
            edges = [(1, 2), (2, 4), (4, 3), (3, 1)]
            model.triangles = [Triangle(i, a, b, 5)
                               for i, (a, b) in enumerate(edges[:count], 1)]
            return model

        ambiguous, unique = disconnected(0.), disconnected(-0.25)
        for change, first, second in (
                ("A", ambiguous, unique), ("B", unique, ambiguous),
                ("AB", ambiguous, ambiguous), ("nodes", unit_square(), unique),
                ("cells", fan(3), fan(4))):
            with self.subTest(change=change):
                self.write_square_input("A", first, fake_result(first))
                self.write_square_input("B", second, fake_result(second))
                self.refuse_square()

    def test_comparison_csv(self):
        values = self.comparison("2", "1", 3, 1)
        self.assertTrue(all(delta == 0 for _, _, delta in values.values()))
        self.write_b(*witness(1000., 1.))
        values = self.comparison("2", "1", 3, 1)
        self.assertEqual(values[1, "rx"], (-2000., -1000., 1000.))
        self.assertAlmostEqual(values[2, "ux"][2], -2000. / 210e9, delta=1e-20)
        for field in ("sxx", "von_mises"):
            self.assertEqual(values[1, field], (4000., 2000., -2000.))

    def test_comparison_opposite_signs(self):
        self.write_b(*witness(-1000., 1.))
        values = self.comparison("2", "1", 3, 1)
        self.assertEqual(values[1, "rx"], (-2000., 1000., 3000.))
        self.assertEqual(values[1, "sxx"], (4000., -2000., -6000.))
        self.assertEqual(values[1, "von_mises"], (4000., 2000., -2000.))

    def preserve_outputs(self):
        for path in (self.x, self.y, self.delta):
            original = path.name.encode("ascii")
            path.write_bytes(original)
            self.addCleanup(lambda p=path, data=original: self.assertEqual(p.read_bytes(), data))

    def test_comparison_overflow(self):
        self.preserve_outputs()
        result = provenance.parse_result_v1(self.text, self.model)
        result.reaction[0][0] = 1e308
        text = solve.format_result(self.model, result)
        self.a.write_bytes(provenance.build_bundle_bytes(self.model, "2", 2., "A", text))
        self.ra.write_bytes(text.encode("ascii"))
        result.reaction[0][0] = -1e308
        self.write_b(self.model, solve.format_result(self.model, result))
        with self.assertRaisesRegex(ProvenanceError, "écart non représentable.*rx"):
            provenance.verify_ab(*self.args, result_a_path=self.ra, result_b_path=self.rb,
                                 extract_a_path=self.x, extract_b_path=self.y,
                                 comparison_path=self.delta)

    def test_comparison_size_limit(self):
        provenance.verify_ab(*self.args, comparison_path=self.delta)
        size = len(self.delta.read_bytes())
        with patch.object(solve, "MAX_RESULT_BYTES", size):
            provenance.verify_ab(*self.args, comparison_path=self.delta)
        self.preserve_outputs()
        with patch.object(solve, "MAX_RESULT_BYTES", size - 1):
            self.assertIn("CSV de comparaison trop volumineux",
                          self.cli(*self.pair("2", "1"), "--comparison", self.delta, code=1))

    def test_comparison_stale_result(self):
        self.preserve_outputs()
        self.rb.write_bytes(b"autre")
        self.assertIn("périmé", self.cli(*self.pair("2", "1"), "--comparison",
                                         self.delta, code=1))

    def test_comparison_different_mesh(self):
        self.preserve_outputs()
        for change in ("nodes", "triangles"):
            with self.subTest(change=change):
                other, text = witness(2000., 1.)
                result = provenance.parse_result_v1(text, other)
                if change == "nodes":
                    other.nodes[1] = Node(2, 2., 0.)
                else:
                    other.triangles[0] = Triangle(1, 2, 3, 1)
                self.write_b(other, solve.format_result(other, result))
                provenance.verify_ab(*self.args)
                self.assertIn("maillages ou numérotations différents",
                              self.cli(*self.pair("2", "1"), "--comparison", self.delta, code=1))

    def test_comparison_rollback_third_replace(self):
        self.preserve_outputs()
        replace = os.replace

        def fail(source, target):
            if Path(target) == self.delta:
                raise OSError("panne simulée")
            return replace(source, target)

        with patch("os.replace", side_effect=fail):
            with self.assertRaises(OutputError):
                provenance.verify_ab(*self.args, extract_a_path=self.x, extract_b_path=self.y,
                                     comparison_path=self.delta)

    def test_identical_v1_different_inputs(self):
        self.assertEqual(self.ra.read_bytes(), self.rb.read_bytes())
        pair = provenance.verify_ab(*self.args)
        a, b = pair["A"], pair["B"]
        self.assertEqual(a["result_sha256"], b["result_sha256"])
        for key in ("model_sha256", "binding_sha256", "factor_hex"):
            self.assertNotEqual(a[key], b[key])
        self.assertEqual(a["model_sha256"], sha256(self.ma.read_bytes()).hexdigest())
        binding = (f"catory-editor-provenance\n1\nA\n{float(2).hex()}\n"
                   f"{a['model_sha256']}\nCATORY-EDITOR-RESULT 1\n"
                   f"{a['result_sha256']}\n")
        self.assertEqual(a["binding_sha256"], sha256(binding.encode()).hexdigest())
        for bundle, model, factor in ((self.a, self.mb, "1"), (self.b, self.ma, "2")):
            with self.assertRaisesRegex(ProvenanceError, "charges"):
                provenance.verify_bundle(bundle, model_path=model, factor_text=factor)
        with self.assertRaisesRegex(ProvenanceError, "facteur"):
            provenance.verify_bundle(self.a, model_path=self.ma, factor_text="1")
        provenance.verify_bundle(self.a, model_path=self.ma, factor_text="2.00")
        with self.assertRaisesRegex(ProvenanceError, "rôle"):
            provenance.verify_ab(self.ma, "2", self.b, self.mb, "1", self.a)
        self.a.write_bytes(provenance.build_bundle_bytes(
            self.model, "2", 2., "single", self.text))
        with self.assertRaisesRegex(ProvenanceError, "single"):
            provenance.verify_ab(*self.args)

    def test_independent_inputs(self):
        for label, change in (
                ("maillage", lambda m: m["nodes"][1].update(x_m=2.)),
                ("E_Pa", lambda m: m["material"].update(E_Pa=70e9)),
                ("nu", lambda m: m["material"].update(nu=0.25)),
                ("épaisseur", lambda m: m.update(thickness_m=0.5)),
                ("appuis", lambda m: m["constraints"][0].update(value_m=0.001)),
                ("charges", lambda m: m["forces"][0].update(value_N=900.)),
                ("groupes", lambda m: m["groups"]["nodes"].update(appui=[1]))):
            with self.subTest(label=label):
                data = self.model.to_dict()
                change(data)
                EditorModel.from_dict(data).save(self.ma)
                with self.assertRaisesRegex(ProvenanceError, label):
                    provenance.verify_ab(*self.args)

    def test_stale_result_and_bare_v1(self):
        self.x.write_bytes(b"x")
        self.y.write_bytes(b"y")
        for path in (self.ra, self.rb):
            raw = path.read_bytes()
            path.write_bytes(raw.replace(b"SOLVE 1", b"SOLVE 2"))
            self.assertIn("périmé", self.cli(*self.pair("2", "1"), code=1))
            self.assertEqual((self.x.read_bytes(), self.y.read_bytes()), (b"x", b"y"))
            path.write_bytes(raw)
        self.cli("verify-bundle", "--model", self.ma, "--factor", "2",
                 "--bundle", self.ra, code=1)

    def test_invalid_json_and_envelope(self):
        raw = self.a.read_bytes()
        for bad in (raw[:-3], b"\xff", b"[" * 2000 + b"]" * 2000,
                    raw.replace(b'"role":', b'"role":"A","role":'),
                    raw.replace(b'"hex":', b'"hex":"x","hex":'),
                    raw.replace(b'"value": 2.0', b'"value": NaN'),
                    raw.replace(b'"value": 2.0', b'"value": Infinity'),
                    raw.replace(b'"value": 2.0', '"value": ٢.٠'.encode())):
            with self.subTest(prefix=bad[:30]):
                self.a.write_bytes(bad)
                with self.assertRaises(ProvenanceError):
                    provenance.load_bundle(self.a)
        for key, value in (
                ("extra", None), ("format", "x"), ("version", True),
                ("version", 1.0), ("integrity", "signed"), ("role", "B"),
                ("role", "bad"), ("result_format", "V2"), ("factor", {}),
                ("model_sha256", "0"*64), ("result_sha256", "1"*64),
                ("binding_sha256", "2"*64), ("result_v1", self.text + " "),
                ("model", {})):
            with self.subTest(key=key):
                data = json.loads(raw)
                data[key] = value
                self.a.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ProvenanceError):
                    provenance.load_bundle(self.a)
        base = self.b.read_bytes()
        for key, value in (("input", "2"), ("input", "１"), ("value", True),
                           ("value", 2), ("hex", "x"), ("extra", 1)):
            data = json.loads(base)
            data["factor"][key] = value
            self.b.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ProvenanceError):
                provenance.load_bundle(self.b)

    def test_v1_validation_even_with_recomputed_hashes(self):
        base = self.a.read_bytes()
        for old, new in (
                ("RESULT 1", "RESULT 2"), ("NODES 3", "NODES 2"),
                ("0.0 0.0", "0.1 0.0"), ("0 1 2", "0 2 1"),
                ("CELLS 1", "CELLS 2"), ("SOLVE 1", "SOLVE -1"),
                ("SOLVE 1", "SOLVE 1.5"), ("SOLVE 1 0.0", "SOLVE 1 -1.0"),
                ("DISPLACEMENTS 3", "DISPLACEMENTS 4"),
                ("REACTIONS 3", "REACTIONS 2"), ("STRESSES 1", "STRESSES 0"),
                ("-2000.0", "nan"), ("-2000.0", "inf"),
                ("4000.0\nEND", "3.0\nEND"), ("END\n", "END"),
                ("END\n", "END\n\n"), ("END\n", "FINÉ\n"),
                ("SOLVE ", "SOLVE  "), ("\n", "\r\n"), ("END\n", "")):
            with self.subTest(old=old, new=new):
                text = self.text.replace(old, new, 1)
                self.assertNotEqual(text, self.text)
                data = json.loads(base)
                data["result_v1"] = text
                data["result_sha256"] = sha256(text.encode()).hexdigest()
                data["binding_sha256"] = provenance.compute_binding_sha256(
                    "A", (2.).hex(), data["model_sha256"], data["result_sha256"])
                self.a.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ProvenanceError):
                    provenance.load_bundle(self.a)

    def test_bounds_and_types(self):
        for limit in ("MAX_MODEL_BYTES", "MAX_RESULT_BYTES", "MAX_BUNDLE_BYTES"):
            with patch.object(provenance, limit, 10):
                with self.assertRaises(ProvenanceError):
                    provenance.load_bundle(self.a)
                with self.assertRaises(ProvenanceError):
                    provenance.build_bundle_bytes(self.model, "2", 2., "A", self.text)
        with self.assertRaises(ProvenanceError):
            provenance.load_bundle(self.root)
        with self.assertRaises(ProvenanceError):
            provenance.verify_bundle(self.a, model_path=self.ma, factor_text="2",
                                     result_path=self.root)
        for role, value in (("C", 2.), ("A", 3.), ("A", True)):
            with self.assertRaises(ProvenanceError):
                provenance.build_bundle(self.model, "2", value, role, self.text)

    def test_usage(self):
        for options in (["--bundle", self.a], ["--role", "A"], ["--bad", "x"],
                        ["--bundle", self.a, "--role"],
                        ["--bundle", "--role", "A"],
                        ["--role", "A", "--bundle", self.a, "--role", "B"],
                        ["--role", "C", "--bundle", self.a]):
            self.cli("solve", self.ma, "2", self.ra, *options, code=2)
        self.cli("verify-bundle", "--factor", "1", code=2)
        self.cli(*self.pair("2", "1"), "--factor-a", "2", code=2)
        self.cli(*self.pair("2", "1"), "--role", "A", code=2)
        for kwargs in ({"role": "A"}, {"bundle_path": self.a},
                       {"role": "C", "bundle_path": self.a}):
            with self.assertRaises(solve.InputError):
                solve.solve_command(self.ma, "2", self.ra, **kwargs)

    def test_collisions_before_work(self):
        alias = self.root / "alias"
        os.link(self.a, alias)
        with patch.object(solve, "heavy_lock") as lock, \
                patch.object(solve, "preflight_memory") as memory, \
                patch.object(solve, "run_plane_solver") as solver:
            for path in (self.ma, self.ra, solve.LOCK_PATH, self.root, self.ma / "file"):
                self.cli("solve", self.ma, "2", self.ra, "--bundle", path,
                         "--role", "A", code=1)
            lock.assert_not_called()
            memory.assert_not_called()
            solver.assert_not_called()
        with patch.object(provenance, "load_model") as read:
            for path in (self.ma, self.mb, self.a, self.b, alias, self.ra, self.rb,
                         self.x, self.y, solve.LOCK_PATH, self.root):
                with self.subTest(comparison=path):
                    self.cli(*self.pair("2", "1"), "--comparison", path, code=1)
            for path in (self.a, alias):
                with self.assertRaises(OutputError):
                    provenance.verify_ab(self.ma, "2", self.a, self.mb, "1", path)
            for path in (self.ma, self.mb, self.a, self.b, alias, self.ra, self.rb,
                         solve.LOCK_PATH, self.root, "", self.x):
                with self.assertRaises(OutputError):
                    provenance.verify_ab(*self.args, extract_a_path=self.x,
                                         extract_b_path=path, result_a_path=self.ra,
                                         result_b_path=self.rb)
            for path in (self.ma, self.a, self.ra, solve.LOCK_PATH, self.root, ""):
                with self.assertRaises(OutputError):
                    provenance.verify_bundle(self.a, model_path=self.ma, factor_text="2",
                                             result_path=self.ra, extract_path=path)
            read.assert_not_called()

    def test_rollback_second_replace(self):
        replace = os.replace
        for first, second in ((self.ra, self.a), (self.x, self.y)):
            original = first.read_bytes() if first.exists() else b"x"
            other = second.read_bytes() if second.exists() else b"y"
            first.write_bytes(original)
            second.write_bytes(other)
            seen = []

            def fail(source, target):
                seen.append(Path(target))
                if Path(target) == second:
                    raise OSError("panne simulée")
                return replace(source, target)

            with patch("os.replace", side_effect=fail), \
                    patch.object(solve, "preflight_memory"), \
                    patch.object(solve.catory, "PlaneModel", plane_class(fake_result(self.model))):
                with self.assertRaises(OutputError):
                    if first == self.ra:
                        solve.solve_command(self.ma, "2", first, bundle_path=second, role="A")
                    else:
                        provenance.verify_ab(*self.args, extract_a_path=first,
                                             extract_b_path=second)
            self.assertEqual(seen[:2], [first, second])
            self.assertEqual(first.read_bytes(), original)
            self.assertEqual(second.read_bytes(), other)

    def mechanics_pair(self, case, mutate=None):
        for role, name, path, bundle, output in (
                ("A", "traction", self.ma, self.a, self.ra),
                ("B", case, self.mb, self.b, self.rb)):
            model, result = analytical_strip(name)
            if role == "B" and mutate is not None:
                mutate(result)
            model.save(path)
            text = solve.format_result(model, result)
            output.write_bytes(text.encode("ascii"))
            bundle.write_bytes(provenance.build_bundle_bytes(model, "0.5", 0.5, role, text))
        single = ["verify-bundle", "--model", self.mb, "--factor", "0.5",
                  "--bundle", self.b, "--role", "B", "--extract", self.y]
        pair = [*self.pair("0.5", "0.5"), "--comparison", self.delta]
        return single, pair

    def test_check_mechanics_accepts_valid_v1_v2_and_prescribed_displacement(self):
        with patch.object(solve.catory.PlaneModel, "solve",
                          side_effect=AssertionError) as solve_mock:
            for case in ("traction", "pressure", "prescribed"):
                with self.subTest(case=case):
                    single, pair = self.mechanics_pair(case)
                    self.y.write_bytes(b"ancien")
                    self.cli(*single, "--check-mechanics")
                    self.assertEqual(self.y.read_bytes(), self.rb.read_bytes())
                    for target in (self.x, self.y, self.delta):
                        target.write_bytes(b"ancien")
                    self.cli(*pair, "--check-mechanics")
                    self.assertEqual(self.x.read_bytes(), self.ra.read_bytes())
                    self.assertEqual(self.y.read_bytes(), self.rb.read_bytes())
                    self.assertIn("sxx", self.delta.read_text(encoding="utf-8"))
            solve_mock.assert_not_called()

    def assert_mechanics_rejected(self, single, pair, message):
        self.cli(*single)
        self.cli(*pair)
        previous = {p: p.name.encode("ascii") for p in (self.x, self.y, self.delta)}
        for path, data in previous.items():
            path.write_bytes(data)
        for command in (single, pair):
            self.assertIn(message, self.cli(*command, "--check-mechanics", code=1))
            for path, data in previous.items():
                self.assertEqual(path.read_bytes(), data)
        with self.assertRaises(ProvenanceError):
            provenance.verify_bundle(self.b, model_path=self.mb, factor_text="0.5",
                                     check_mechanics=True)
        with self.assertRaises(ProvenanceError):
            provenance.verify_ab(self.ma, "0.5", self.a, self.mb, "0.5", self.b,
                                 check_mechanics=True)

    def test_check_mechanics_rejects_physical_mutants_and_preserves_targets(self):
        def translate(result):
            for displacement in result.displacement:
                displacement[0] += 1e-3

        def redistribute(result):
            # Les nœuds 1 et 3 ont x = 0, donc le moment global reste nul.
            result.reaction[0][1] += 1000.
            result.reaction[2][1] -= 1000.

        for case, mutate in (("traction", reverse_sxx), ("traction", translate),
                             ("prescribed", translate), ("traction", redistribute)):
            with self.subTest(case=case, mutant=mutate.__name__):
                single, pair = self.mechanics_pair(case, mutate)
                self.assert_mechanics_rejected(single, pair, "mécanique échouée")

    def test_check_mechanics_unavailable_and_usage(self):
        single, pair = self.mechanics_pair("pressure")
        with patch.dict(sys.modules, {"catory._linear_balance": None}):
            self.assert_mechanics_rejected(single, pair, "indisponible")
        with self.assertRaises(solve.InputError):
            provenance.verify_bundle(self.b, model_path=self.mb, factor_text="0.5",
                                     check_mechanics=1)
        with self.assertRaises(solve.InputError):
            provenance.verify_ab(self.ma, "0.5", self.a, self.mb, "0.5", self.b,
                                 check_mechanics=1)
        for command in (single, pair):
            self.cli(*command, "--check-mechanics", "--check-mechanics", code=2)

    def test_legacy_and_single_same_bytes(self):
        plane = plane_class(fake_result(self.model))
        with patch.object(solve, "preflight_memory"), \
                patch.object(solve.catory, "PlaneModel", plane):
            self.cli("solve", self.ma, "2", self.x)
            self.cli("solve", self.ma, "2", self.y, "--role", "single",
                     "--bundle", self.a)
        self.assertEqual(self.x.read_bytes(), self.y.read_bytes())
        self.cli("verify-bundle", "--model", self.ma, "--factor", "2",
                 "--bundle", self.a, "--result", self.x, "--role", "single")
        self.assertEqual(len(plane.instances), 2)

    def test_example_workflows(self):
        for a, b, fa, fb in (
                (traction_strip.build_model(), traction_strip.build_model(), "1", "0.5"),
                (cantilever_2d.build_model(210e9), cantilever_2d.build_model(70e9), "1", "1")):
            plane = plane_class(fake_result(a))
            with self.subTest(fb=fb), patch.object(solve, "preflight_memory"), \
                    patch.object(solve.catory, "PlaneModel", plane):
                self.workflow(a, b, fa, fb)
                self.assertEqual([p.young for p in plane.instances],
                                 [a.material.E_Pa, b.material.E_Pa])
                if fb == "0.5":
                    self.assertIn(("force", min(a.nodes_in_group("right")) - 1,
                                   10500., None, None), plane.instances[1].calls)


@unittest.skipUnless(REAL_ENABLED, "Blood plane désactivé par défaut, GO P6 requis")
class RealProvenanceTests(CliCase):
    def test_real_series_material_permutation_and_cross_rejection(self):
        from ui.editor.tests.test_editor import series_model

        mh, rh, bh = (self.root / name for name in ("mh.json", "h.txt", "h.json"))
        models = {}
        for role, group, path, result, bundle in (
                ("A", "west", self.ma, self.ra, self.a),
                ("B", "east", self.mb, self.rb, self.b),
                ("single", None, mh, rh, bh)):
            model = series_model(self.root)
            if group:
                model.assign_material(group, 70e9, 0.1)
            model.save(path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["version"],
                             3 if group else 2)
            models[role] = EditorModel.load(path)
            self.assertEqual(models[role].to_dict(), model.to_dict())
            self.cli("solve", path, "1", result, "--bundle", bundle, "--role", role)

        values = self.comparison("1", "1", 6, 4, check_mechanics=True)
        for node in range(1, 7):
            delta = 100e-6 if node in (2, 5) else 0.
            self.assertAlmostEqual(values[node, "ux"][2], delta, delta=1e-11)

        def check_displacements(displacements, interface, end, energy):
            for i, (ux, uy) in enumerate(displacements):
                self.assertAlmostEqual(ux, (0., interface, end)[i % 3], delta=1e-11)
                self.assertAlmostEqual(uy, 6e-6 if i >= 3 else 0., delta=1e-11)
            # Travail à charge croissante, -21 kN sur chacun des nœuds 3 et 6.
            work = 0.5 * sum(-21000. * displacements[i][0] for i in (2, 5))
            self.assertAlmostEqual(work, energy, delta=1e-6)

        for column, interface in enumerate((-150e-6, -50e-6)):
            with self.subTest(role=("A", "B")[column]):
                displacements = [(values[i, "ux"][column], values[i, "uy"][column])
                                 for i in range(1, 7)]
                check_displacements(displacements, interface, -200e-6, 4.2)
                left = [values[i, "rx"][column] for i in (1, 4)]
                for rx in left:
                    self.assertAlmostEqual(rx, 21000., delta=0.01)
                self.assertAlmostEqual(sum(left), 42000., delta=0.01)
                for cell in range(1, 5):
                    for field, expected in (("sxx", -21e6), ("syy", 0.),
                                            ("sxy", 0.), ("von_mises", 21e6)):
                        self.assertAlmostEqual(values[cell, field][column], expected, delta=1.)

        self.cli("verify-bundle", "--model", mh, "--factor", "1", "--bundle", bh,
                 "--role", "single", "--result", rh, "--check-mechanics")
        homogeneous = provenance.parse_result_v1(rh.read_text(encoding="ascii"), models["single"])
        check_displacements(homogeneous.displacement, -50e-6, -100e-6, 2.1)

        for role, path, other_result in (("B", self.mb, self.ra), ("A", self.ma, self.rb)):
            with self.subTest(crossed_model=role):
                crossed = self.root / f"crossed-{role}.json"
                crossed.write_bytes(provenance.build_bundle_bytes(
                    models[role], "1", 1., role, other_result.read_text(encoding="ascii")))
                args = ["verify-bundle", "--model", path, "--factor", "1",
                        "--bundle", crossed, "--role", role, "--result", other_result]
                self.cli(*args)
                self.assertIn("mécanique échouée", self.cli(*args, "--check-mechanics", code=1))

    def test_real_persistent_pressure_mixed_frozen_and_check_mechanics(self):
        mixed_a = supported_strip()
        mixed_a.add_pressure("p", "right", 21e6)
        for node in (2, 4):
            mixed_a.force(node, "x", 4200.)
        mixed_a.save(self.ma)
        mixed_b = EditorModel.load(self.ma)
        mixed_b.set_thickness(0.02)
        mixed_b.save(self.mb)
        frozen = supported_strip()
        frozen.pressure_group("right", 21e6)
        frozen.set_thickness(0.02)
        mf = self.root / "frozen.json"
        rf = self.root / "frozen.txt"
        bf = self.root / "frozen-bundle.json"
        frozen.save(mf)

        for model, result, bundle, role in ((self.ma, self.ra, self.a, "A"),
                                            (self.mb, self.rb, self.b, "B"),
                                            (mf, rf, bf, "single")):
            self.cli("solve", model, "1", result, "--bundle", bundle, "--role", role)
        self.cli(*self.pair("1", "1"), "--comparison", self.delta, "--check-mechanics")
        self.assertIn("sxx", self.delta.read_text(encoding="utf-8"))
        self.cli("verify-bundle", "--model", mf, "--factor", "1", "--bundle", bf,
                 "--role", "single", "--result", rf, "--check-mechanics")

        parsed = provenance.parse_result_v1(self.ra.read_text(encoding="ascii"), mixed_a)
        reverse_sxx(parsed)
        mutant = self.root / "mutant.json"
        mutant.write_bytes(provenance.build_bundle_bytes(
            mixed_a, "1", 1., "A", solve.format_result(mixed_a, parsed)))
        args = ["verify-bundle", "--model", self.ma, "--factor", "1",
                "--bundle", mutant, "--role", "A"]
        self.cli(*args)
        self.assertIn("mécanique échouée", self.cli(*args, "--check-mechanics", code=1))

    def test_renumbered_unit_square_exact_match(self):
        self.workflow(unit_square(), unit_square(True), "1", "0.5")
        self.check_square(real=True)
        self.refuse_square_mutants()

    def test_traction_strip(self):
        model = traction_strip.build_model()
        self.workflow(model, model, "1", "0.5")
        values = self.comparison("1", "0.5", 4, 2)
        self.assertEqual(len(values), 24)
        for i, node in enumerate(model.nodes, 1):
            self.assertAlmostEqual(values[i, "ux"][2], -5e-5 * node.x_m, delta=1e-11)
            self.assertAlmostEqual(values[i, "uy"][2], 1.5e-5 * node.y_m, delta=1e-11)
            rx = 10500. if node.x_m == 0. else 0.
            self.assertAlmostEqual(values[i, "rx"][2], rx, delta=0.01)
            self.assertAlmostEqual(values[i, "ry"][2], 0., delta=0.01)
        for i in (1, 2):
            for field in ("sxx", "von_mises"):
                self.assertAlmostEqual(values[i, field][2], -10.5e6, delta=1.)
            for field in ("syy", "sxy"):
                self.assertAlmostEqual(values[i, field][2], 0., delta=1.)
